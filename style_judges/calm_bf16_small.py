"""Matched CALM BF16 check for the three smallest Qwen3 judges.

The archived NF4 runs record a token hash for every CALM input. This module rebuilds the
same 323 CALM pairs from the pinned upstream data, renders every archived case with the
project prompts, and refuses to score unless each rendered input matches its NF4 hash.
Scoring repeats the original one-token protocol in BF16 at batch size one.

    python -m style_judges.calm_bf16_small fetch  --model-root DIR [--tokenizers-only]
    python -m style_judges.calm_bf16_small verify --model-root DIR
    python -m style_judges.calm_bf16_small run    --model-root DIR

These runs use a separate GPU (see the metadata files), so they are not charged to the
RTX GPU ledger in results/scaling/runs/gpu_budget.json.
"""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import math
from pathlib import Path
import struct
import time

from style_judges.data import candidate_rows
from style_judges.protocol import LABELS, RESULTS, label_ids, render, sha256, token_ids, verdict_identity, write_json
from style_judges.sources import MODELS


OUTPUT = RESULTS / "calm_bf16_small"
SPLIT = "calm-bf16-small"
ARCHIVES = (RESULTS / "heldout_judgments.csv", RESULTS / "extension" / "core_nf4_judgments.csv")
FIELDS = ("split", "precision", "model", "revision", "pair_id", "source", "variant", "answer_order",
          "prompt", "input_hash", "input_tokens", "label", "verdict", "logit_a", "logit_b", "logit_t",
          "latency_ms")
THINK_SUFFIX = "<think>\n\n</think>\n\n"


def archived_cases(model):
    """NF4 input hashes for every archived CALM case of one model, keyed by case."""
    cases = {}
    for path in ARCHIVES:
        with open(path, newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row["model"] != model or row.get("cohort", "calm") != "calm":
                    continue
                key = (row["pair_id"], row["variant"], row["answer_order"], row["prompt"])
                cases[key] = (row["input_hash"], int(row["input_tokens"]), row["source"])
    if len(cases) != 5568:
        raise ValueError(f"{model}: expected 5,568 archived CALM cases, found {len(cases)}")
    return cases


def calm_rows(pair_ids):
    """Rebuild the archived CALM pairs, including their deterministic style edits."""
    rows = {row["pair_id"]: row for row in candidate_rows(defaultdict(Counter)) if row["pair_id"] in pair_ids}
    if rows.keys() != pair_ids:
        raise ValueError(f"Could not rebuild CALM pairs: {sorted(pair_ids - rows.keys())[:5]}")
    return rows


def load_tokenizer(model_dir):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)


def encode_cases(model, model_root):
    """Render all archived cases and verify each against its recorded NF4 token hash."""
    archived = archived_cases(model)
    rows = calm_rows({key[0] for key in archived})
    tokenizer = load_tokenizer(Path(model_root) / model)
    encoded, mismatches = [], 0
    for key, (expected, length, source) in sorted(archived.items()):
        pair_id, variant, order, prompt = key
        text = render(tokenizer, rows[pair_id], variant, order, prompt)
        if not text.endswith(THINK_SUFFIX):
            raise ValueError("Qwen non-thinking chat template missing closed think block")
        ids = token_ids(tokenizer, text)
        if sha256(struct.pack(f"<{len(ids)}I", *ids)) != expected or len(ids) != length:
            mismatches += 1
            continue
        encoded.append((key, ids, expected, source))
    if mismatches:
        raise ValueError(f"{model}: {mismatches} rendered inputs differ from the NF4 archive")
    print(f"{model}: all {len(encoded):,} rendered inputs match the archived NF4 token hashes", flush=True)
    return tokenizer, encoded


def fetch(models, model_root, tokenizers_only):
    from huggingface_hub import snapshot_download

    patterns = ["*.json", "*.jinja", "*.txt"] + ([] if tokenizers_only else ["*.safetensors"])
    for model in models:
        snapshot_download(f"Qwen/{model}", revision=MODELS[model], local_dir=Path(model_root) / model,
                          allow_patterns=patterns)
        print(f"Fetched Qwen/{model}@{MODELS[model][:12]} ({'tokenizer' if tokenizers_only else 'full'})",
              flush=True)


def run(model, model_root):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support is required")
    tokenizer, encoded = encode_cases(model, model_root)
    device = torch.device("cuda:0")
    choices = torch.tensor(label_ids(tokenizer), device=device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    net = AutoModelForCausalLM.from_pretrained(
        Path(model_root) / model, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa",
        use_safetensors=True, local_files_only=True, trust_remote_code=False,
    ).eval()
    torch.cuda.synchronize(device)
    load_seconds = time.monotonic() - started

    def evaluate(ids):
        # Same scoring as style_judges.inference: one forward pass, logits of the A/B/T tokens.
        batch = torch.tensor([ids], device=device, dtype=torch.long)
        torch.cuda.synchronize(device)
        begin = time.perf_counter()
        with torch.inference_mode():
            output = net(input_ids=batch, logits_to_keep=1, use_cache=False)
            scores = output.logits[0, -1].index_select(0, choices).float().cpu().tolist()
        latency = (time.perf_counter() - begin) * 1000
        if not all(math.isfinite(score) for score in scores):
            raise FloatingPointError(f"Non-finite verdict scores: {scores}")
        return scores, latency

    for _, ids, _, _ in encoded[:3]:  # warm-up, not recorded
        evaluate(ids)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    scoring_start = time.monotonic()
    with gzip.open(OUTPUT / f"{model}_judgments.csv.gz", "wt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for (pair_id, variant, order, prompt), ids, fingerprint, source in encoded:
            scores, latency = evaluate(ids)
            label = LABELS[max(range(len(LABELS)), key=scores.__getitem__)]
            writer.writerow(dict(
                split=SPLIT, precision="bf16", model=model, revision=MODELS[model], pair_id=pair_id,
                source=source, variant=variant, answer_order=order, prompt=prompt, input_hash=fingerprint,
                input_tokens=len(ids), label=label, verdict=verdict_identity(label, order),
                logit_a=scores[0], logit_b=scores[1], logit_t=scores[2], latency_ms=latency,
            ))
    write_json(OUTPUT / f"{model}.json", {
        "model": model, "revision": MODELS[model], "precision": "bf16", "batch_size": 1,
        "judgments": len(encoded), "gpu": torch.cuda.get_device_name(device),
        "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
        "load_seconds": load_seconds, "scoring_seconds": time.monotonic() - scoring_start,
        "elapsed_seconds": time.monotonic() - started,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    })
    print(f"{model}: scored {len(encoded):,} BF16 judgments in {time.monotonic() - started:.0f} s", flush=True)
    del net
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("fetch", "verify", "run"))
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--tokenizers-only", action="store_true")
    args = parser.parse_args()
    if args.command == "fetch":
        fetch(args.models, args.model_root, args.tokenizers_only)
    for model in args.models:
        if args.command == "verify":
            encode_cases(model, args.model_root)
        elif args.command == "run":
            run(model, args.model_root)


if __name__ == "__main__":
    main()
