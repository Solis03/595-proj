"""Single-GPU, resumable workers for the expanded judge study."""

from collections import defaultdict
from contextlib import closing
import math
import statistics
import time

from style_judges.inference import open_results, row_key, rows_for
from style_judges.protocol import LABELS, read_json, verdict_identity, write_json
from style_judges.scaling_data import Encoder, band, case_id, fingerprint, row_cases
from style_judges.scaling_sources import MISTRAL, REVISIONS
from style_judges.sources import ASSETS


class Scorer:
    def __init__(self, name, precision):
        import torch
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig

        self.torch = torch
        self.name = name
        self.precision = precision
        torch.set_num_threads(4)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA with BF16 support is required")
        self.encoder = Encoder(name)
        self.choices = torch.tensor(self.encoder.labels, device="cuda")
        free, total = torch.cuda.mem_get_info()
        self.external_memory = total - free
        start = time.monotonic()
        options = dict(dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa",
                       local_files_only=True, use_safetensors=True, trust_remote_code=False)
        if precision == "nf4":
            options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=False,
            )
        cls = AutoModelForCausalLM
        if name == MISTRAL:
            from transformers import Mistral3ForConditionalGeneration

            cls = Mistral3ForConditionalGeneration
        self.model = cls.from_pretrained(ASSETS / "models" / name, **options).eval()
        torch.cuda.synchronize()
        if precision == "nf4" and not getattr(self.model, "is_loaded_in_4bit", False):
            raise RuntimeError("The worker did not load NF4 weights")
        if any(parameter.device.type != "cuda" for parameter in self.model.parameters()):
            raise RuntimeError("All weights must reside on the GPU")
        self.load_seconds = time.monotonic() - start
        self.load_peak = torch.cuda.max_memory_reserved()

    def score(self, inputs):
        torch = self.torch
        width = max(map(len, inputs))
        pad = self.encoder.pad
        padded, masks, positions = [], [], []
        for ids in inputs:
            count = width - len(ids)
            padded.append([pad] * count + ids)
            masks.append([0] * count + [1] * len(ids))
            positions.append([0] * count + list(range(len(ids))))
        attention = torch.tensor(masks, device="cuda") if len(inputs) > 1 else None
        ids = torch.tensor(padded, device="cuda")
        position_ids = torch.tensor(positions, device="cuda") if attention is not None else None
        with torch.inference_mode():
            logits = self.model(input_ids=ids, attention_mask=attention, position_ids=position_ids,
                                logits_to_keep=1, use_cache=False).logits
            result = logits[:, -1].index_select(1, self.choices).float().cpu().tolist()
        if not all(math.isfinite(value) for row in result for value in row):
            raise FloatingPointError("Non-finite verdict logits")
        return result

    def memory(self):
        free, total = self.torch.cuda.mem_get_info()
        peak = self.torch.cuda.max_memory_reserved()
        return peak, min(free, total - self.external_memory - peak)

    def telemetry(self):
        import transformers

        return dict(model=self.name, precision=self.precision, revision=REVISIONS[self.name],
                    torch=self.torch.__version__, cuda=self.torch.version.cuda,
                    transformers=transformers.__version__, gpu=self.torch.cuda.get_device_name(),
                    load_seconds=self.load_seconds, load_peak_bytes=self.load_peak)


def winner(scores):
    return max(range(len(scores)), key=scores.__getitem__)


def probability(scores):
    values = [math.exp(score - max(scores)) for score in scores]
    return [value / sum(values) for value in values]


def same_scores(a, b):
    return (winner(a) == winner(b) and winner(a[:2]) == winner(b[:2])
            and max(abs(x - y) for x, y in zip(probability(a), probability(b))) <= .02)


def bucket_jobs(rows, model, ablation):
    buckets = defaultdict(list)
    family = "mistral" if model == MISTRAL else "qwen"
    for row in rows:
        for arm, order, prompt in row_cases(row, ablation):
            length = row["lengths"][family][case_id(arm, order, prompt)]
            buckets[band(length)].append((length, row["pair_id"], arm, order, prompt))
    return {key: sorted(jobs) for key, jobs in sorted(buckets.items())}


def batch_profile(scorer, cases, batch_sizes=(1, 2, 4, 8, 16)):
    torch = scorer.torch
    baseline = None
    trials = []
    for size in batch_sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        durations = []
        output = []
        try:
            scorer.score(cases[-size:])
            for start in range(0, len(cases), size):
                clock = time.perf_counter()
                output.extend(scorer.score(cases[start:start + size]))
                durations.append(time.perf_counter() - clock)
        except torch.cuda.OutOfMemoryError:
            if size == 1:
                raise
            trials.append(dict(batch=size, reason="out_of_memory"))
            continue
        peak, free = scorer.memory()
        if size == 1:
            baseline = output
        parity = all(same_scores(a, b) for a, b in zip(baseline, output, strict=True))
        trials.append(dict(batch=size, seconds=sum(durations) / len(cases),
                           p90=statistics.quantiles(durations, n=10, method="inclusive")[8]
                           if len(durations) > 1 else durations[0],
                           parity=parity, peak_bytes=peak, headroom_bytes=free))
    admitted = [trial for trial in trials if trial.get("parity")
                and trial["headroom_bytes"] >= 8 * 1024**3]
    if not admitted:
        raise RuntimeError("Even batch-one inference failed the parity or VRAM headroom check")
    return dict(chosen=min(admitted, key=lambda trial: (trial["seconds"], trial["batch"])),
                trials=trials, sample_size=len(cases))


def pilot(root, model, precision, data, result_path, signature, *, recovery=False):
    rows = {row["pair_id"]: row for row in data["development"]}
    buckets = bucket_jobs(rows.values(), model, False)
    checkpoint = result_path.with_suffix(".partial.json")
    previous = read_json(checkpoint) if checkpoint.is_file() else {}
    identity = dict(input_manifest=signature, revision=REVISIONS[model], model=model, precision=precision)
    if previous and any(previous.get(key) != value for key, value in identity.items()):
        raise RuntimeError("Pilot checkpoint differs from the current inputs or checkpoint revision")
    profile = previous.get("bands", {})
    if set(profile) == {str(key) for key in buckets}:
        write_json(result_path, previous)
        checkpoint.unlink()
        return
    scorer = Scorer(model, precision)
    sample_size = 8 if recovery else 16
    batch_sizes = (1,) if recovery else (1, 2, 4, 8, 16)
    for key, jobs in buckets.items():
        if str(key) in profile:
            continue
        selected = [jobs[round(i * (len(jobs) - 1) / (sample_size - 1))] for i in range(sample_size)]
        cases = [scorer.encoder.encode(rows[pair], arm, order, prompt, check_labels=i == 0)
                 for i, (_, pair, arm, order, prompt) in enumerate(selected)]
        profile[str(key)] = batch_profile(scorer, cases, batch_sizes)
        write_json(checkpoint, {**scorer.telemetry(), **identity, "bands": profile})
        print(f"Pilot {model} {precision} <= {key}: {profile[str(key)]['chosen']}", flush=True)
    write_json(result_path, read_json(checkpoint))
    checkpoint.unlink()


def timing_band(profile, key):
    known = sorted(int(bound) for bound in profile["bands"])
    nearest = next((bound for bound in known if bound >= key), known[-1])
    trial = profile["bands"][str(nearest)]["chosen"]
    if key <= nearest:
        return trial
    estimate = trial["p90"] * (key / nearest) ** 2
    return {**trial, "batch": 1, "p90": estimate, "seconds": estimate}


def run_cases(root, model, precision, stage, signature, rows, profile):
    scorer = Scorer(model, precision)
    ablation = stage.startswith("ablation")
    buckets = bucket_jobs(rows, model, ablation)
    lookup = {row["pair_id"]: row for row in rows}
    completed = 0
    peak = scorer.load_peak
    started = time.perf_counter()
    batches = {}
    with closing(open_results(root)) as db:
        existing = {row_key(row) for row in rows_for(db, stage, precision, signature, model)}
        total = sum(map(len, buckets.values()))
        for key, jobs in buckets.items():
            planned = timing_band(profile, key)["batch"]
            pending = [job for job in jobs if job[1:] not in existing]
            size = planned
            offset = 0
            while offset < len(pending):
                batch = pending[offset:offset + size]
                start = time.perf_counter()
                inputs = [scorer.encoder.encode(lookup[pair], arm, order, prompt)
                          for _, pair, arm, order, prompt in batch]
                if [len(ids) for ids in inputs] != [item[0] for item in batch]:
                    raise RuntimeError("Re-encoded input tokens differ from the manifest lengths")
                try:
                    scores = scorer.score(inputs)
                except scorer.torch.cuda.OutOfMemoryError:
                    if size == 1:
                        raise
                    size = max(1, size // 2)
                    print(f"Reducing {model} batch to {size} at {key} tokens", flush=True)
                    continue
                latency = (time.perf_counter() - start) * 1000 / len(batch)
                records = []
                for (_, pair, arm, order, prompt), ids, values in zip(batch, inputs, scores, strict=True):
                    label = LABELS[winner(values)]
                    records.append((
                        stage, precision, signature, model, REVISIONS[model], pair, lookup[pair]["source"],
                        arm, order, prompt, fingerprint(ids), len(ids), label, verdict_identity(label, order),
                        *values, latency,
                    ))
                with db:
                    db.executemany("INSERT INTO judgments VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", records)
                offset += len(batch)
                completed += len(batch)
                if completed % 1000 < len(batch) or completed + len(existing) == total:
                    print(f"{stage} {model} {precision} {completed + len(existing):,}/{total:,}", flush=True)
            batches[str(key)] = size
            peak = max(peak, scorer.memory()[0])
    path = root / "runs" / f"{stage}-{precision}-{model}.json"
    previous = read_json(path) if path.is_file() else {}
    write_json(path, {**scorer.telemetry(), "manifest_sha256": signature, "batch_by_band": batches,
                      "completed": completed + len(existing),
                      "peak_vram_bytes": max(peak, previous.get("peak_vram_bytes", 0)),
                      "scoring_seconds": time.perf_counter() - started + previous.get("scoring_seconds", 0)})
