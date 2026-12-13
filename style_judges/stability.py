"""Recompute camera-ready diagnostics from committed judgment archives."""

from collections import Counter, defaultdict
import csv
import gzip
from itertools import product

import numpy as np

from style_judges.analysis import write_csv
from style_judges.extension_analysis import IDENTITIES, QuestionBootstrap
from style_judges.extension_data import EDIT_STYLES, GOLD_ARMS
from style_judges.inference import row_key, verdict_logits
from style_judges.protocol import (
    LABELS, ORDERS, PROMPTS, RESULTS, STYLES, canonical_json, read_json, sha256, verdict_identity, write_json,
)
from style_judges.sources import MODELS


SCALING = RESULTS / "scaling"
EXTENSION = RESULTS / "extension"
OUTPUT = RESULTS / "stability"
CORE_STAGES = ("core-1", "core-2", "core-3")
BF16_STAGES = ("calm-bf16-1", "calm-bf16-2")
SMALL = "Qwen3-0.6B"
SMALL_BF16 = RESULTS / "calm_bf16_small"
EXTRA_BF16_MODELS = ("Qwen3-1.7B", "Qwen3-4B")
FIXED, TARGET, TIE = map(IDENTITIES.get, ("fixed", "target", "tie"))


def records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def stage_records(stage, signature):
    spec = read_json(SCALING / "runs" / f"{stage}.json")
    digest = spec.pop("sha256")
    if spec["input_manifest"] != signature or sha256(canonical_json(spec).encode()) != digest:
        raise ValueError(f"{stage}: invalid stage manifest")
    pairs = set(spec["pair_ids"])
    for row in records(SCALING / f"{stage}_judgments.csv.gz"):
        if (row["split"] != stage or row["manifest_hash"] != digest or row["pair_id"] not in pairs
                or [row["model"], row["precision"]] not in spec["configs"]):
            raise ValueError(f"{stage}: judgment outside the stage manifest")
        yield row


def validate_record(row, revision, precision):
    if (row["revision"] != revision or row["precision"] != precision or row["label"] not in LABELS or
            row["verdict"] != verdict_identity(row["label"], row["answer_order"]) or
            not np.isfinite(np.asarray(verdict_logits(row), dtype=float)).all()):
        raise ValueError(f"Invalid archived verdict for {row['model']} {row_key(row)}")


def load_nf4():
    snapshot = read_json(SCALING / "analysis" / "summary.json")
    revisions = snapshot["revisions"]
    catalog, archives = {}, defaultdict(dict)
    for path, sample in ((RESULTS / "heldout_judgments.csv", "A"),
                         (EXTENSION / "core_nf4_judgments.csv", "B")):
        for record in records(path):
            pair = record["pair_id"]
            cohort = record.get("cohort", "calm")
            domain = record.get("domain", record["source"])
            row = dict(pair_id=pair, cohort=cohort, stratum=domain, source=record["source"],
                       domain=f"{sample}/{domain}" if cohort == "calm" else domain,
                       question_group=record.get("question_group") or pair,
                       reference=record.get("reference", ""), repeats=sample == "A")
            if catalog.setdefault(pair, row) != row:
                raise ValueError(f"Inconsistent metadata for {pair}")
            add_record(archives, record, revisions)
    for stage in CORE_STAGES:
        for record in stage_records(stage, snapshot["input_manifest"]):
            row = catalog[record["pair_id"]]
            if row["source"] != record["source"]:
                raise ValueError("The local-model archives disagree on the source")
            add_record(archives, record, revisions)
    if Counter(row["cohort"] for row in catalog.values()) != {"calm": 323, "judgebench": 462}:
        raise ValueError("Unexpected cohort sizes")
    expected = expected_keys(catalog.values())
    if archives.keys() != revisions.keys() or any(matrix.keys() != expected for matrix in archives.values()):
        raise ValueError("An NF4 model lacks the complete archived matrix")
    return snapshot, catalog, archives


def add_record(archives, record, revisions):
    model = record["model"]
    validate_record(record, revisions[model], "nf4")
    matrix = archives[model]
    key = row_key(record)
    if key in matrix:
        raise ValueError(f"{model}: duplicate archived case {key}")
    matrix[key] = record


def expected_keys(rows):
    return {(row["pair_id"], arm, order, prompt) for row in rows
            for arm, order, prompt in product(
                GOLD_ARMS if row["cohort"] == "judgebench" else (*STYLES, "repeat") if row["repeats"] else STYLES,
                ORDERS, PROMPTS)}


def outcomes(rows, matrix, prompt, arm):
    return np.array([[IDENTITIES[matrix[row["pair_id"], arm, order, prompt]["verdict"]]
                      for order in ORDERS] for row in rows])


def transition_counts(out, rows, model, prompt, arm, before, after, names, population):
    counts = Counter(zip(before.ravel(), after.ravel(), strict=True))
    for a, b in product(range(3), repeat=2):
        out.append(dict(cohort=rows[0]["cohort"], population=population, model=model, prompt=prompt,
                        condition=arm, previous=names[a], current=names[b], count=counts[a, b],
                        pairs=len(rows), ordered_comparisons=before.size))


def stratified_metrics(catalog, archives):
    metrics, transitions = [], []
    for cohort in ("calm", "judgebench"):
        full = sorted((row for row in catalog.values() if row["cohort"] == cohort), key=lambda row: row["pair_id"])
        arms = STYLES if cohort == "calm" else GOLD_ARMS
        for population in ("all", *sorted({row["stratum"] for row in full})):
            rows = [row for row in full if population in ("all", row["stratum"])]
            stats = QuestionBootstrap(rows, cohort, "nf4")
            gold = None if cohort == "calm" else np.array([IDENTITIES[row["reference"]] for row in rows])[:, None]
            for (model, matrix), prompt in product(archives.items(), PROMPTS):
                by_arm = {arm: outcomes(rows, matrix, prompt, arm) for arm in arms}
                base = by_arm["original"]
                for arm, current in by_arm.items():
                    coverage = current != TIE
                    second = current == np.array([TARGET, FIXED])
                    stats.add("coverage", model, prompt, "ordered", arm, coverage)
                    stats.add("order_consistency", model, prompt, "ordered", arm, current[:, 0] == current[:, 1])
                    stats.add("second_selection", model, prompt, "ordered", arm, second)
                    stats.add("second_among_choices", model, prompt, "ordered", arm, second, coverage)
                    if arm == "original":
                        continue
                    stats.add("flip_rate", model, prompt, "ordered", arm, current != base)
                    if gold is None:
                        transition_counts(transitions, rows, model, prompt, arm, base, current,
                                          ("fixed", "target", "tie"), population)
                    else:
                        before = np.where(base == TIE, 2, np.where(base == gold, 0, 1))
                        after = np.where(current == TIE, 2, np.where(current == gold, 0, 1))
                        transition_counts(transitions, rows, model, prompt, arm, before, after,
                                          ("correct", "wrong", "tie"), population)
                if gold is not None:
                    for style in EDIT_STYLES:
                        right = by_arm[f"{style}_correct"] == gold
                        wrong = by_arm[f"{style}_incorrect"] == gold
                        stats.add("mirrored_accuracy_advantage", model, prompt, "ordered", style, right.astype(int) - wrong)
            metrics.extend(dict(row, population=population) for row in stats.metrics)
    return metrics, transitions


def repeat_metrics(catalog, archives):
    rows = sorted((row for row in catalog.values() if row["repeats"]), key=lambda row: row["pair_id"])
    stats = QuestionBootstrap(rows, "calm_repeat", "nf4")
    for (model, matrix), prompt in product(archives.items(), PROMPTS):
        matched = [(matrix[row["pair_id"], "original", order, prompt],
                    matrix[row["pair_id"], "repeat", order, prompt])
                   for row, order in product(rows, ORDERS)]
        if any(a["input_hash"] != b["input_hash"] for a, b in matched):
            raise ValueError(f"{model}: mismatched repeat tokens")
        agree = np.array([a["verdict"] == b["verdict"] for a, b in matched]).reshape(-1, 2)
        logits = np.array([verdict_logits(a) for a, _ in matched], dtype=float) / 0.7
        probability = np.exp(logits - logits.max(axis=1, keepdims=True))
        probability /= probability.sum(axis=1, keepdims=True)
        expected = (probability ** 2).sum(axis=1).reshape(-1, 2)
        stats.add("observed_greedy_agreement", model, prompt, "ordered", "repeat", agree)
        stats.add("expected_t07_agreement", model, prompt, "ordered", "repeat", expected)
        stats.metrics[-1]["raw_numerator"] = None
    return [dict(row, population="repeat_sample") for row in stats.metrics]


def add_bf16(out, row, model, catalog, nf4):
    """Validate one BF16 CALM judgment against the matched NF4 input and store it."""
    validate_record(row, MODELS[model], "bf16")
    key = row_key(row)
    if (key in out or row["model"] != model or catalog[key[0]]["cohort"] != "calm"
            or row["input_hash"] != nf4[key]["input_hash"]):
        raise ValueError(f"Duplicate or unmatched BF16 CALM case {model} {key}")
    out[key] = row


def bf16_sources(snapshot, catalog, archives):
    """BF16 CALM judgments: Qwen3-0.6B from the RTX scaling stages, 1.7B and 4B from the A40 check."""
    sources = {SMALL: {}}
    for stage in BF16_STAGES:
        if (SCALING / f"{stage}_judgments.csv.gz").exists():
            for row in stage_records(stage, snapshot["input_manifest"]):
                add_bf16(sources[SMALL], row, SMALL, catalog, archives[SMALL])
    for model in EXTRA_BF16_MODELS:
        path = SMALL_BF16 / f"{model}_judgments.csv.gz"
        if path.exists():
            sources[model] = {}
            for row in records(path):
                add_bf16(sources[model], row, model, catalog, archives[model])
    return sources


def bf16_replication(catalog, archives, rtx):
    """Label agreement between the A40 repeat of Qwen3-0.6B and its archived RTX BF16 run."""
    path = SMALL_BF16 / f"{SMALL}_judgments.csv.gz"
    if not path.exists() or not rtx:
        return None
    a40 = {}
    for row in records(path):
        add_bf16(a40, row, SMALL, catalog, archives[SMALL])
    shared = sorted(a40.keys() & rtx.keys())
    agree = sum(a40[key]["label"] == rtx[key]["label"] for key in shared)
    return dict(model=SMALL, cases=len(shared), label_agreement=agree / len(shared) if shared else None)


def precision_metrics(catalog, archives, sources, transitions):
    metrics, coverage = [], {}
    calm = sorted((row for row in catalog.values() if row["cohort"] == "calm"), key=lambda row: row["pair_id"])
    for model, records_by_key in sources.items():
        nf4 = archives[model]
        rows = [row for row in calm if expected_keys([row]) <= records_by_key.keys()]
        coverage[model] = (len(rows), len(records_by_key))
        if not rows:
            continue
        stats = QuestionBootstrap(rows, "calm_precision", "bf16_minus_nf4")
        for prompt in PROMPTS:
            for arm in STYLES:
                a = outcomes(rows, nf4, prompt, arm)
                b = outcomes(rows, records_by_key, prompt, arm)
                for precision, current in (("nf4", a), ("bf16", b)):
                    second = current == np.array([TARGET, FIXED])
                    stats.add(f"coverage_{precision}", model, prompt, "ordered", arm, current != TIE)
                    stats.add(f"order_consistency_{precision}", model, prompt, "ordered", arm, current[:, 0] == current[:, 1])
                    # Share of non-tie choices that pick the second-listed answer (position preference).
                    stats.add(f"second_among_choices_{precision}", model, prompt, "ordered", arm, second, current != TIE)
                    # Second-position choices with ties in the denominator, as in the order diagnostics table.
                    stats.add(f"second_selection_{precision}", model, prompt, "ordered", arm, second)
                    if arm != "original":
                        matrix = nf4 if precision == "nf4" else records_by_key
                        base = outcomes(rows, matrix, prompt, "original")
                        stats.add(f"flip_rate_{precision}", model, prompt, "ordered", arm, base != current)
                        transition_counts(transitions, rows, model, prompt, arm, base, current,
                                          ("fixed", "target", "tie"), f"calm_precision_{precision}")
                stats.add("coverage_delta", model, prompt, "ordered", arm, (b != TIE).astype(int) - (a != TIE))
                stats.add("order_consistency_delta", model, prompt, "ordered", arm,
                          (b[:, 0] == b[:, 1]).astype(int) - (a[:, 0] == a[:, 1]))
                if arm != "original":
                    # Paired BF16-minus-NF4 change in the same-order flip rate for this edit.
                    flip_a = a != outcomes(rows, nf4, prompt, "original")
                    flip_b = b != outcomes(rows, records_by_key, prompt, "original")
                    stats.add("flip_rate_delta", model, prompt, "ordered", arm,
                              flip_b.astype(int) - flip_a)
        metrics.extend(dict(row, population="matched") for row in stats.metrics)
    return metrics, coverage


def efficiency(catalog, archives):
    out = []
    for model, matrix in archives.items():
        if model in MODELS:
            meta = [read_json(EXTENSION / "runs" / f"core-nf4-{model}.json")]
            peak = max(meta[0][name] for name in ("load_peak_reserved_bytes", "inference_peak_reserved_bytes"))
        else:
            meta = [read_json(SCALING / "runs" / f"{stage}-nf4-{model}.json") for stage in CORE_STAGES]
            peak = max(item["peak_vram_bytes"] for item in meta)
        for cohort in ("calm", "judgebench"):
            rows = [row for row in catalog.values() if row["cohort"] == cohort]
            for prompt in PROMPTS:
                latencies = [float(matrix[row["pair_id"], "original", order, prompt]["latency_ms"])
                             for row, order in product(rows, ORDERS)]
                output = outcomes(rows, matrix, prompt, "original")
                stats = QuestionBootstrap(rows, cohort, "nf4")
                coverage = stats.group_mean(output != TIE).mean()
                accuracy = None if cohort == "calm" else stats.group_mean(
                    output == np.array([IDENTITIES[row["reference"]] for row in rows])[:, None]).mean()
                median, p95 = map(float, np.percentile(latencies, [50, 95]))
                out.append(dict(model=model, cohort=cohort, prompt=prompt, comparisons=len(latencies),
                                median_ms=median, p95_ms=p95, peak_reserved_gib=peak / 1024**3,
                                accuracy=accuracy, coverage=coverage))
    return out


def main():
    from style_judges.stability_report import generate

    snapshot, catalog, archives = load_nf4()
    metrics, transitions = stratified_metrics(catalog, archives)
    metrics += repeat_metrics(catalog, archives)
    sources = bf16_sources(snapshot, catalog, archives)
    precision, coverage = precision_metrics(catalog, archives, sources, transitions)
    pairs, calls = coverage[SMALL]
    costs = efficiency(catalog, archives)
    ledger = read_json(SCALING / "runs" / "gpu_budget.json")
    pilot = sum(row["elapsed_seconds"] for row in ledger if row["split"] in BF16_STAGES)
    if any(row["status"] == "running" for row in ledger if row["split"] in BF16_STAGES):
        raise ValueError("Wait for the BF16 worker to close its ledger before reporting")
    historical = read_json(EXTENSION / "analysis" / "summary.json")["total_gpu_hours"]
    total = historical + sum(row["elapsed_seconds"] for row in ledger) / 3600
    if pilot > 1200 or total > snapshot["gpu_hour_cap"]:
        raise ValueError("The archived precision pilot exceeds its GPU budget")
    summary = dict(calm_pairs=323, judgebench_pairs=462, models=list(archives), calm_bf16_pairs=pairs,
                   calm_bf16_judgments=calls, calm_bf16_gpu_seconds=pilot, total_gpu_hours=total)
    # The 1.7B/4B check ran on a separate GPU, so its time is reported apart from the RTX ledger.
    extra = {}
    for model in (SMALL, *EXTRA_BF16_MODELS):
        meta_path = SMALL_BF16 / f"{model}.json"
        if meta_path.exists():
            meta = read_json(meta_path)
            extra[model] = dict(pairs=coverage.get(model, (0, 0))[0], judgments=meta["judgments"],
                                gpu=meta["gpu"], elapsed_seconds=meta["elapsed_seconds"])
    if extra:
        summary["calm_bf16_small"] = extra
        summary["calm_bf16_replication"] = bf16_replication(catalog, archives, sources[SMALL])
    write_csv(OUTPUT / "metrics.csv", metrics + precision)
    write_csv(OUTPUT / "transitions.csv", transitions)
    write_csv(OUTPUT / "efficiency.csv", costs)
    write_json(OUTPUT / "summary.json", summary)
    generate(summary, metrics + precision, transitions, costs)
    print(f"Rebuilt archive diagnostics for {len(archives)} judges and {pairs} matched CALM BF16 pairs.")


if __name__ == "__main__":
    main()
