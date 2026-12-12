"""Run the seven-checkpoint study under a cumulative 12 GPU-hour cap."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
from statistics import fmean
import sys
import threading
import time

from style_judges.extension import EXTENSION_RESULTS, charged, original_seconds
from style_judges.extension_data import digest
from style_judges.inference import exclusive_supervisor, open_results, row_key, rows_for
from style_judges.protocol import RESULTS, read_json, write_json
from style_judges.scaling_data import BANDS, PROFILES, ROOT, band, freeze, groups, job_keys, load_inputs, panel, prepare
from style_judges.scaling_sources import ABLATION_MODELS, CHECKPOINTS, LARGE, fetch
from style_judges.scaling_worker import bucket_jobs, pilot, run_cases, timing_band
from style_judges.sources import ROOT as REPOSITORY, ASSETS


CAP = 12 * 3600
PILOT = .6 * 3600
PILOT_RECOVERY = 6 * 60
CORE = 6.5 * 3600
PRECISION = 1.25 * 3600
ABLATION = 3600
STOP_BUFFER = 10
CORE_CONFIGS = tuple((name, "nf4") for name in CHECKPOINTS)
CORE_STAGES = ("core-1", "core-2", "core-3")
CALM_BF16_STAGES = ("calm-bf16-1", "calm-bf16-2")
CALM_BF16_CONFIGS = (("Qwen3-0.6B", "bf16"),)
CALM_BF16_ALLOWANCE = 20 * 60
LARGE_CONFIGS = tuple((name, "bf16") for name in LARGE)
ABLATION_CONFIGS = tuple((name, "nf4") for name in ABLATION_MODELS)


def historical_seconds():
    path = EXTENSION_RESULTS / "runs" / "gpu_budget.json"
    if path.is_file():
        entries = read_json(path)
        if any(entry["status"] == "running" for entry in entries):
            raise RuntimeError("The existing GPU ledger has an active worker")
        return original_seconds() + charged(entries)
    return 3600 * read_json(EXTENSION_RESULTS / "analysis" / "summary.json")["total_gpu_hours"]


class Budget:
    def __init__(self, root):
        self.root = root
        self.prior = historical_seconds()
        self.path = root / "runs" / "gpu_budget.json"
        self.entries = read_json(self.path) if self.path.is_file() else []
        self.reconcile()

    @property
    def left(self):
        return CAP - self.prior - charged(self.entries)

    def reconcile(self):
        import psutil

        for entry in self.entries:
            if entry["status"] != "running":
                continue
            pid = entry.get("worker_pid")
            if pid and psutil.pid_exists(pid):
                try:
                    process = psutil.Process(pid)
                    start = datetime.fromisoformat(entry["started_utc"]).timestamp()
                    if process.create_time() >= start - 2 and "style_judges.scaling" in process.cmdline():
                        raise RuntimeError(f"Interrupted supervisor left worker {pid} active")
                except psutil.NoSuchProcess:
                    pass
            entry.update(status="interrupted", elapsed_seconds=entry["worker_budget_seconds"])
        if self.entries:
            write_json(self.path, self.entries)

    def launch(self, stage, model, precision, limit):
        allowance = min(limit, self.left)
        if allowance <= STOP_BUFFER + 2:
            raise TimeoutError(f"No GPU time remains for {stage}")
        start = time.monotonic()
        deadline = start + allowance - STOP_BUFFER
        entry = dict(split=stage, model=model, precision=precision, status="running",
                     started_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=0,
                     worker_budget_seconds=allowance)
        self.entries.append(entry)
        write_json(self.path, self.entries)
        command = [sys.executable, "-m", "style_judges.scaling", "_worker", "--output", str(self.root),
                   "--stage", stage, "--model", model, "--precision", precision,
                   "--deadline", str(deadline)]
        state = "failed"
        environment = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                           PYTHONUNBUFFERED="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
        try:
            with subprocess.Popen(command, cwd=REPOSITORY, env=environment) as process:
                try:
                    entry["worker_pid"] = process.pid
                    write_json(self.path, self.entries)
                    code = process.wait(timeout=max(0.1, deadline - time.monotonic()))
                    if code == 124:
                        raise TimeoutError(f"{stage} worker met its GPU deadline")
                    if code:
                        raise subprocess.CalledProcessError(code, command)
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait(timeout=STOP_BUFFER / 2)
            state = "complete"
        except (TimeoutError, subprocess.TimeoutExpired):
            state = "timeout"
            raise
        finally:
            entry.update(elapsed_seconds=time.monotonic() - start, status=state)
            write_json(self.path, self.entries)


def profile_path(root, model, precision):
    return root / "runs" / f"pilot-{precision}-{model}.json"


def snapshot_ready(model):
    if model not in CHECKPOINTS:
        return True
    folder = ASSETS / "models" / model
    index = folder / "model.safetensors.index.json"
    return index.is_file() and all((folder / name).is_file()
                                   for name in set(read_json(index)["weight_map"].values()))


def run_pilots(root, budget, ready_only=False):
    for model, precision in PROFILES:
        path = profile_path(root, model, precision)
        if not path.is_file():
            if not snapshot_ready(model):
                if ready_only:
                    continue
                raise FileNotFoundError(f"Complete the pinned snapshot download for {model}")
            remaining = PILOT - charged(budget.entries, "pilot")
            interrupted = any(
                entry["split"] in ("pilot", "pilot-recovery") and entry["status"] in ("timeout", "interrupted")
                and (entry["model"], entry["precision"]) == (model, precision)
                for entry in budget.entries
            )
            if interrupted or remaining <= STOP_BUFFER + 2:
                recovery = PILOT_RECOVERY - charged(budget.entries, "pilot-recovery")
                budget.launch("pilot-recovery", model, precision, recovery)
            else:
                budget.launch("pilot", model, precision, remaining)
    return {(model, precision): read_json(profile_path(root, model, precision))
            for model, precision in PROFILES if profile_path(root, model, precision).is_file()}


class Forecast:
    def __init__(self, rows, profiles, configs, ablation=False, observed=None):
        self.costs = Counter()
        self.load = sum(profiles[config]["load_seconds"] + 12 for config in configs)
        for model, precision in configs:
            profile = profiles[model, precision]
            for bound, jobs in bucket_jobs(rows, model, ablation).items():
                trial = timing_band(profile, bound)
                seconds = max(trial["seconds"], trial["p90"] / trial["batch"]) * 1.2 + .004
                if observed and (model, bound) in observed:
                    seconds = observed[model, bound] * 1.15 + .004
                for _, pair, *_ in jobs:
                    self.costs[pair] += seconds

    def predict(self, rows, blocks=1):
        return blocks * self.load + sum(self.costs[row["pair_id"]] for row in rows)


def measured_core_timings(root, signature):
    samples = defaultdict(list)
    with closing(open_results(root)) as db:
        for stage in CORE_STAGES[:2]:
            if not (root / "runs" / f"{stage}.json").is_file():
                continue
            spec = load_stage(root, stage, signature)
            for item in db.execute(
                "SELECT model, input_tokens, latency_ms FROM judgments "
                "WHERE split = ? AND precision = 'nf4' AND manifest_hash = ?",
                (stage, spec["sha256"]),
            ):
                samples[item["model"], band(item["input_tokens"])].append(item["latency_ms"] / 1000)
    return {key: fmean(values) for key, values in samples.items() if len(values) >= 20}


def keep_groups(rows, selected):
    selected = set(selected)
    return [row for row in rows if row["question_group"] in selected]


def fitting_prefix(rows, order, accepts):
    low, high = 0, len(order)
    while low < high:
        middle = (low + high + 1) // 2
        if accepts(keep_groups(rows, order[:middle])):
            low = middle
        else:
            high = middle - 1
    return keep_groups(rows, order[:low])


def choose_core(rows, forecast, seconds, precision_ids):
    calm = [row for row in rows if row["cohort"] == "calm"]
    judge = [row for row in rows if row["cohort"] == "judgebench"]
    calm_order = groups(calm, "scaling-calm")
    judge_order = groups(judge, "scaling-judgebench")
    anchors = {row["question_group"] for row in judge if row["pair_id"] in precision_ids}
    judge_order.sort(key=lambda group: group not in anchors)

    def fits(subset):
        return forecast.predict(subset, blocks=2) <= seconds

    selected = fitting_prefix(judge, judge_order, lambda sub: fits(calm + sub))
    if len(groups(selected, "count")) >= min(150, len(judge_order)) and fits(calm + selected):
        return calm + selected
    target = keep_groups(judge, judge_order[:150])
    selected = fitting_prefix(calm, calm_order, lambda sub: fits(target + sub))
    if len(selected) >= min(100, len(calm)) and fits(target + selected):
        return selected + fitting_prefix(judge, judge_order, lambda sub: fits(selected + sub))
    for step in range(100, 0, -1):
        smaller = keep_groups(calm, calm_order[:max(1, step * min(100, len(calm_order)) // 100)])
        smaller += keep_groups(judge, judge_order[:max(1, step * min(150, len(judge_order)) // 100)])
        if fits(smaller):
            return smaller
    raise TimeoutError("Timing pilot cannot fit a matched NF4 comparison")


def record_stage(root, stage, rows, configs, signature):
    spec = {"stage": stage, "input_manifest": signature, "pair_ids": sorted(row["pair_id"] for row in rows),
            "configs": [list(item) for item in configs]}
    spec["sha256"] = digest(spec)
    freeze(root / "runs" / f"{stage}.json", spec)
    return spec


def load_stage(root, stage, input_signature):
    spec = read_json(root / "runs" / f"{stage}.json")
    metadata = {key: value for key, value in spec.items() if key != "sha256"}
    if digest(metadata) != spec["sha256"] or metadata["input_manifest"] != input_signature:
        raise RuntimeError(f"The {stage} run manifest changed")
    return spec


def complete(root, spec, rows, model, precision):
    with closing(open_results(root)) as db:
        records = rows_for(db, spec["stage"], precision, spec["sha256"], model)
    actual = {row_key(item) for item in records}
    expected = job_keys(rows, spec["stage"].startswith("ablation"))
    if actual - expected:
        raise RuntimeError(f"Unexpected judgments in the frozen {spec['stage']} results")
    return actual == expected


def reuse_reference(root, spec, signature, rows):
    path = root / "runs" / "ablation-reference.json"
    if not path.is_file():
        return
    reference = load_stage(root, "ablation-reference", signature)
    pairs = {row["pair_id"] for row in rows}
    with closing(open_results(root)) as db, db:
        existing = rows_for(db, "ablation-reference", "nf4", reference["sha256"], ABLATION_MODELS[0])
        db.executemany(
            "INSERT OR IGNORE INTO judgments VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [(spec["stage"], row["precision"], spec["sha256"], *tuple(row)[3:])
             for row in existing if row["pair_id"] in pairs],
        )


def run_stage(root, budget, stage, rows, configs, signature, limit):
    if not rows:
        return False
    spec = record_stage(root, stage, rows, configs, signature)
    if stage == "ablation":
        reuse_reference(root, spec, signature, rows)
    for model, precision in configs:
        if complete(root, spec, rows, model, precision):
            continue
        for attempt in range(2):
            try:
                budget.launch(stage, model, precision, min(budget.left, limit - charged(budget.entries, stage)))
                break
            except subprocess.CalledProcessError:
                if attempt:
                    raise
            except (TimeoutError, subprocess.TimeoutExpired) as error:
                print(f"{stage} paused: {error}", flush=True)
                return False
        if not complete(root, spec, rows, model, precision):
            raise RuntimeError(f"{stage} completed without all {model} judgments")
    return True


def split_core(rows):
    first = set()
    for cohort in ("calm", "judgebench"):
        order = groups([row for row in rows if row["cohort"] == cohort], "scaling-block")
        first.update(order[:(len(order) + 1) // 2])
    return keep_groups(rows, first), [row for row in rows if row["question_group"] not in first]


def frozen_selection(root, name, rows, signature, select):
    path = root / "runs" / f"{name}-selection.json"
    if not path.is_file():
        selected = select()
        spec = {"input_manifest": signature, "pair_ids": sorted(row["pair_id"] for row in selected)}
        freeze(path, spec | {"sha256": digest(spec)})
    spec = read_json(path)
    if (spec["input_manifest"] != signature
            or spec["sha256"] != digest({key: value for key, value in spec.items() if key != "sha256"})):
        raise RuntimeError(f"{name} selection no longer matches the frozen inputs")
    ids = set(spec["pair_ids"])
    result = [row for row in rows if row["pair_id"] in ids]
    if len(result) != len(ids):
        raise RuntimeError(f"{name} selection includes an unavailable pair")
    return result


def run(root, ready_only=False):
    with exclusive_supervisor(RESULTS), exclusive_supervisor(root):
        budget = Budget(root)
        signature, data = load_inputs(root)
        profiles = run_pilots(root, budget, ready_only)
        if ready_only:
            return
        rubric_reserve = max(0, ABLATION - charged(budget.entries, "ablation-reference"))
        core_available = budget.left - PRECISION - rubric_reserve
        planned = Forecast(data["heldout"], profiles, CORE_CONFIGS)
        if planned.predict(data["heldout"], 2) > core_available:
            core_available = min(core_available, CORE)
        core = frozen_selection(root, "core", data["heldout"], signature, lambda: choose_core(
            data["heldout"], planned, core_available, data["precision_ids"],
        ))
        print(f"Frozen NF4 matrix: {dict(Counter(row['cohort'] for row in core))}, "
              f"{planned.predict(core, 2) / 3600:.2f} forecast GPU-hours", flush=True)
        matched = []
        for stage, block in zip(CORE_STAGES, split_core(core)):
            if block and run_stage(root, budget, stage, block, CORE_CONFIGS, signature,
                                   budget.left - PRECISION - rubric_reserve + charged(budget.entries, stage)):
                matched += block
            elif block:
                break
        if not matched:
            return

        if len(matched) == len(core):
            matched_groups = {row["question_group"] for row in matched}
            remaining = [row for row in data["heldout"] if row["question_group"] not in matched_groups]
            additional_cost = Forecast(remaining, profiles, CORE_CONFIGS,
                                       observed=measured_core_timings(root, signature))
            stage = CORE_STAGES[2]
            available = budget.left - PRECISION - rubric_reserve
            additional = frozen_selection(root, stage, remaining, signature, lambda: fitting_prefix(
                remaining, groups(remaining, "scaling-core-remaining"),
                lambda subset: additional_cost.predict(subset) <= available - STOP_BUFFER,
            ))
            if additional:
                print(f"Additional matched NF4 matrix: {dict(Counter(row['cohort'] for row in additional))}, "
                      f"{additional_cost.predict(additional) / 3600:.2f} forecast GPU-hours", flush=True)
                if run_stage(root, budget, stage, additional, CORE_CONFIGS, signature,
                             available + charged(budget.entries, stage)):
                    matched += additional

        candidates = panel(data, matched)
        rubric_forecast = Forecast(candidates, profiles, ABLATION_CONFIGS, ablation=True)
        ablation = frozen_selection(root, "ablation", candidates, signature, lambda: fitting_prefix(
            candidates, groups(candidates, "scaling-rubric"),
            lambda subset: rubric_forecast.predict(subset) <= budget.left - PRECISION - STOP_BUFFER,
        ))
        run_stage(root, budget, "ablation", ablation, ABLATION_CONFIGS, signature,
                  budget.left - PRECISION + charged(budget.entries, "ablation"))

        precision_ids = set(data["precision_ids"])
        precision = [row for row in matched if row["pair_id"] in precision_ids]
        precision_cost = Forecast(matched, profiles, LARGE_CONFIGS)
        if len(precision) != len(precision_ids):
            print(f"Matched core contains {len(precision)}/{len(precision_ids)} historical BF16 pairs", flush=True)
        if precision and ((root / "runs" / "precision.json").is_file()
                          or precision_cost.predict(precision) <= budget.left - STOP_BUFFER):
            exact = run_stage(root, budget, "precision", precision, LARGE_CONFIGS, signature,
                              budget.left + charged(budget.entries, "precision"))
            if exact:
                precision_groups = {row["question_group"] for row in precision}
                candidates = [row for row in matched
                              if row["cohort"] == "judgebench" and row["question_group"] not in precision_groups]
                extra = frozen_selection(root, "precision-extra", candidates, signature, lambda: fitting_prefix(
                    candidates, groups(candidates, "scaling-precision"),
                    lambda subset: precision_cost.predict(subset) <= budget.left - 120,
                ))
                run_stage(root, budget, "precision-extra", extra, LARGE_CONFIGS, signature,
                          budget.left + charged(budget.entries, "precision-extra"))
        print(f"Cumulative GPU worker time: {(CAP - budget.left) / 3600:.3f} hours", flush=True)


def run_calm_bf16(root):
    from style_judges.scaling_analysis import export_raw

    with exclusive_supervisor(RESULTS), exclusive_supervisor(root):
        budget = Budget(root)
        signature, data = load_inputs(root)
        calm = [row for row in data["heldout"] if row["cohort"] == "calm"]
        first = [row for row in calm if "repeat" in row["answer_variants"]]
        second = [row for row in calm if "repeat" not in row["answer_variants"]]
        if (len(first), len(second)) != (100, 223):
            raise ValueError("The archived CALM precision pilot requires both frozen held-out samples")

        def time_left():
            return min(budget.left, CALM_BF16_ALLOWANCE - sum(charged(budget.entries, stage)
                                                             for stage in CALM_BF16_STAGES))

        first_stage, second_stage = CALM_BF16_STAGES
        if run_stage(root, budget, first_stage, first, CALM_BF16_CONFIGS, signature,
                     time_left() + charged(budget.entries, first_stage)):
            # Use charged runtime, including startup, for a conservative projection.
            estimate = 1.5 * charged(budget.entries, first_stage) * len(job_keys(second)) / len(job_keys(first))
            if ((root / "runs" / f"{second_stage}.json").is_file()
                    or estimate <= time_left() - STOP_BUFFER):
                run_stage(root, budget, second_stage, second, CALM_BF16_CONFIGS, signature,
                          time_left() + charged(budget.entries, second_stage))
        counts = export_raw(root, signature, {row["pair_id"]: row for row in calm}, {},
                            stages=CALM_BF16_STAGES)
        print(f"CALM BF16 exports: {counts}; cumulative GPU time {(CAP - budget.left) / 3600:.3f} h",
              flush=True)


def worker(args):
    timeout = threading.Timer(max(0, args.deadline - time.monotonic()), os._exit, args=(124,))
    timeout.daemon = True
    timeout.start()
    try:
        signature, data = load_inputs(args.output)
        if args.stage in ("pilot", "pilot-recovery"):
            pilot(args.output, args.model, args.precision, data,
                  profile_path(args.output, args.model, args.precision), signature,
                  recovery=args.stage == "pilot-recovery")
        else:
            spec = load_stage(args.output, args.stage, signature)
            if [args.model, args.precision] not in spec["configs"]:
                raise RuntimeError("Worker model and precision were outside the frozen stage")
            allowed = set(spec["pair_ids"])
            source = "ablation" if args.stage.startswith("ablation") else "heldout"
            rows = [row for row in data[source] if row["pair_id"] in allowed]
            profile = ({"bands": {str(bound): {"chosen": {"batch": 1}} for bound in BANDS}}
                       if args.stage in CALM_BF16_STAGES
                       else read_json(profile_path(args.output, args.model, args.precision)))
            run_cases(args.output, args.model, args.precision, args.stage, spec["sha256"], rows, profile)
    finally:
        timeout.cancel()


def run_reference(root):
    with exclusive_supervisor(RESULTS), exclusive_supervisor(root):
        budget = Budget(root)
        signature, data = load_inputs(root)
        run_stage(root, budget, "ablation-reference", panel(data, data["heldout"]),
                  ABLATION_CONFIGS[:1], signature, ABLATION)


def download_checkpoint(model, ranges):
    for attempt in range(2):
        try:
            fetch(model, ranges=ranges)
            if not snapshot_ready(model):
                raise FileNotFoundError(f"Missing weight shards for {model}")
            return
        except OSError as error:
            if attempt:
                raise
            print(f"Resuming {model} after a transfer error: {error}", flush=True)


def pipeline(root, ranges):
    from style_judges.scaling_analysis import analyze
    from style_judges.scaling_report import build_pdf

    if not (root / "data" / "inputs.json").is_file():
        fetch(tokenizers_only=True, ranges=ranges)
        prepare(root)
    else:
        load_inputs(root)
    with ThreadPoolExecutor(max_workers=2) as pool:
        transfers = {pool.submit(download_checkpoint, model, ranges): model
                     for model in CHECKPOINTS if not snapshot_ready(model)}
        run(root, ready_only=True)
        run_reference(root)
        issues = []
        for transfer in as_completed(transfers):
            model = transfers[transfer]
            try:
                transfer.result()
            except (OSError, RuntimeError, ValueError) as error:
                print(f"Checkpoint transfer failed for {model}: {error}", flush=True)
                issues.append(model)
                continue
            print(f"Checkpoint ready for the CUDA pilot: {model}", flush=True)
            run(root, ready_only=True)
    try:
        if issues:
            raise RuntimeError(f"Checkpoint transfer incomplete for {', '.join(issues)}")
        run(root)
    finally:
        analyze(root)
        if root == ROOT:
            build_pdf()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fetch", "prepare", "run", "pilot", "reference",
                                            "calm-bf16", "analyze", "pipeline", "_worker"))
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--model")
    parser.add_argument("--tokenizers-only", action="store_true")
    parser.add_argument("--ranges", action="store_true")
    parser.add_argument("--precision", choices=("nf4", "bf16"))
    parser.add_argument("--stage")
    parser.add_argument("--deadline", type=float)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.command == "fetch":
        fetch(args.model, args.tokenizers_only, args.ranges)
    elif args.command == "prepare":
        prepare(args.output)
    elif args.command in ("pilot", "run"):
        run(args.output, ready_only=args.command == "pilot")
    elif args.command == "reference":
        run_reference(args.output)
    elif args.command == "calm-bf16":
        run_calm_bf16(args.output)
    elif args.command == "pipeline":
        with exclusive_supervisor(args.output / "pipeline"):
            pipeline(args.output, args.ranges)
    elif args.command == "analyze":
        from style_judges.scaling_analysis import analyze

        analyze(args.output)
    else:
        worker(args)


if __name__ == "__main__":
    main()
