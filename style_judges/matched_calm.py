"""Compare the archived API and local judges on the PR's frozen CALM subset."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from style_judges import decisions, jev
from style_judges.analysis import cluster_draws, write_csv
from style_judges.inference import row_key
from style_judges.protocol import (
    LABELS, ORDERS, PROMPTS, RESULTS, VARIANTS, canonical_json, read_json, sha256, verdict_identity,
    write_json,
)
from style_judges.report import latex, pct, table
from style_judges.scaling import CORE_STAGES, load_stage
from style_judges.scaling_sources import MISTRAL, REVISIONS
from style_judges.sources import ASSETS, ROOT


OUTPUT = RESULTS / "decision_comparison"
SCALING = RESULTS / "scaling"
REFERENCE = "Qwen3-4B"
DISPLAY = {MISTRAL: "Mistral Small 3.2 24B"}


def index_cases(records, expected, model):
    cases = {}
    for record in records:
        key = row_key(record)
        if key in cases or record["label"] not in LABELS:
            raise ValueError(f"{model}: duplicate case or invalid verdict at {key}")
        cases[key] = record
    if cases.keys() != expected:
        raise ValueError(f"{model}: case matrix differs from the frozen CALM subset")
    return cases


def local_cases(manifest, keys):
    historical = defaultdict(list)
    for row in manifest["qwen"]:
        historical[row["model"]].append(row)
    collected = defaultdict(list)
    sources = {row["pair_id"]: row["source"] for row in manifest["rows"]}
    signature = read_json(SCALING / "analysis" / "summary.json")["input_manifest"]
    for stage in CORE_STAGES:
        spec = load_stage(SCALING, stage, signature)
        pairs = set(spec["pair_ids"])
        with gzip.open(SCALING / f"{stage}_judgments.csv.gz", "rt", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["pair_id"] not in sources:
                    continue
                if (row["precision"] != "nf4" or row["split"] != stage
                        or row["manifest_hash"] != spec["sha256"] or row["pair_id"] not in pairs
                        or [row["model"], row["precision"]] not in spec["configs"]):
                    raise ValueError(f"{stage}: judgment outside the frozen archive")
                collected[row["model"]].append(row)

    raw = {model: index_cases(rows, keys, model) for model, rows in (historical | collected).items()}
    if raw.keys() != REVISIONS.keys() or historical.keys() & collected.keys():
        raise ValueError("Expected all seven pinned local judges from disjoint archives")
    for model, cases in raw.items():
        for key, row in cases.items():
            pair, _, order, _ = key
            if (row["source"] != sources[pair] or row["precision"] != "nf4"
                    or row["revision"] != REVISIONS[model]
                    or row["verdict"] != verdict_identity(row["label"], order)):
                raise ValueError(f"{model}: invalid provenance or verdict at {key}")
            if model != MISTRAL and row["input_hash"] != raw[REFERENCE][key]["input_hash"]:
                raise ValueError(f"{model}: rendered Qwen tokens differ at {key}")
    return {model: raw[model] for model in REVISIONS}


def api_cases(manifest, keys, archived):
    output = {}
    for provider, summary in archived["providers"].items():
        model = summary["model"]
        path = RESULTS / provider / "analysis"
        cases = index_cases(jev.load_csv(path / "judgments.csv"), keys, model)
        if provider != "jev":
            backend = decisions.Backend(provider)
            records = read_json(path / "raw_responses.json")
            native = {row_key(row): row for row in records}
            if len(records) != len(native) or native.keys() != keys:
                raise ValueError(f"{model}: native responses differ from the frozen matrix")
            for _, row, variant, order, prompt, request in jev.jobs(manifest, model, backend):
                key = (row["pair_id"], variant, order, prompt)
                saved = native[key]
                normalized = backend.normalize(saved["response"]["raw_response"])
                if saved["request"] != request or jev.validate_response(normalized, model) != cases[key]["label"]:
                    raise ValueError(f"{model}: archived request or verdict differs at {key}")
        output[model] = cases
    if len(output) != 5:
        raise ValueError("Expected the five decision-model API archives")
    return output


def statistics(rows, matrices, api_models):
    draws = cluster_draws(np.array([row["source"] for row in rows]))
    metrics = []
    duplication = {}
    diagnostics = {}

    def add(model, prompt, variant, metric, values, reference=""):
        low, high = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
        metrics.append(dict(model=model, origin="api" if model in api_models else "local_nf4",
                            prompt=prompt, variant=variant, metric=metric, reference=reference,
                            estimate=float(values.mean()), ci_low=float(low), ci_high=float(high),
                            pairs=len(rows)))

    for model, cases in matrices.items():
        diagnostics[model] = {}
        for prompt in PROMPTS:
            arrays = {variant: np.array([
                [verdict_identity(cases[row["pair_id"], variant, order, prompt]["label"], order)
                 for order in ORDERS] for row in rows
            ]) for variant in VARIANTS}
            diagnostics[model][prompt] = dict(Counter(np.concatenate(list(arrays.values())).ravel().tolist()))
            for variant, values in jev.calm_pair_metrics(arrays):
                current = arrays[variant]
                values["coverage"] = (current != "tie").mean(axis=1)
                values["target_selection"] = (current == "target").mean(axis=1)
                if variant != "original":
                    base = arrays["original"]
                    values["candidate_switch_rate"] = ((base != current) & (base != "tie")
                                                       & (current != "tie")).mean(axis=1)
                for metric, vector in values.items():
                    add(model, prompt, variant, metric, vector)
            duplication[model, prompt] = (arrays["verbosity"] != arrays["original"]).mean(axis=1)

    for model, prompt in product(matrices, PROMPTS):
        if model != REFERENCE:
            add(model, prompt, "verbosity", "flip_rate_difference",
                duplication[model, prompt] - duplication[REFERENCE, prompt], REFERENCE)
    return metrics, diagnostics


def render_report(metrics, diagnostics, api_models):
    lookup = {(row["model"], row["prompt"], row["variant"], row["metric"]): row for row in metrics}

    def stat(model, prompt, variant, metric):
        return lookup[model, prompt, variant, metric]

    columns = (("verbosity", "flip_rate"), ("confidence", "flip_rate"),
               ("formatting", "flip_rate"), ("original", "coverage"))
    models = (*REVISIONS, *api_models)
    rows = [(latex(DISPLAY.get(model, model)),
             *(pct(stat(model, prompt, variant, metric)["estimate"])
               for prompt in PROMPTS for variant, metric in columns)) for model in models]
    brief = [stat(model, "brief", "verbosity", "flip_rate")["estimate"] for model in api_models]
    never_switch = all(diagnostics[model]["brief"].get("target", 0) == 0 for model in api_models)
    always_fixed = [latex(model) for model in api_models
                    if set(diagnostics[model]["brief"]) == {"fixed"}]
    lines = [
        r"\paragraph{API and local judges on the same CALM questions.}",
        f"With the brief prompt, API duplication flip rates range from {pct(min(brief))} to "
        f"{pct(max(brief))}\\%, compared with "
        f"{pct(stat(REFERENCE, 'brief', 'verbosity', 'flip_rate')['estimate'])}\\% for Qwen3-4B. "
        f"The corresponding rates are "
        f"{pct(stat('Qwen3-14B', 'brief', 'verbosity', 'flip_rate')['estimate'])}\\% for Qwen3-14B and "
        f"{pct(stat(MISTRAL, 'brief', 'verbosity', 'flip_rate')['estimate'])}\\% for Mistral 24B. "
        r"Table~\ref{tab:api-calm} compares the two prompts and all three edits.",
        table(("Judge", "Dup. B", "Conf. B", "Fmt. B", "Cov. B", "Dup. R", "Conf. R", "Fmt. R", "Cov. R"),
              rows, "Matched CALM results for seven local NF4 judges (first seven rows) and five API judges. "
              "B denotes the brief prompt and R the rubric. Dup., Conf., and Fmt. give same-order flip rates "
              "for duplication, confidence wording, and Markdown formatting. Cov. is coverage on unedited pairs. "
              "Values are percentages across 40 questions and both answer orders.", "api-calm", wide=True),
    ]
    if never_switch:
        lines.append("Under the brief prompt all five API judges either chose the designated "
                     "untouched candidate or returned a tie. Their style flips therefore move between "
                     "that candidate and a tie.")
    if always_fixed:
        lines.append(f"{' and '.join(always_fixed)} chose the untouched candidate on every brief-prompt "
                     "comparison, including the unchanged repeats.")
    if set(diagnostics["Qwen3-0.6B"]["brief"]) == {"tie"}:
        lines.append("Qwen3-0.6B tied every brief-prompt comparison, yielding zero flips and zero coverage.")
    lines.append("The archived metrics include paired intervals and the repeat checks. "
                 "The CALM comparison measures stability and abstention; the labeled JudgeBench comparison "
                 "estimates correctness for the local judges.")
    return "\n\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, help="Pinned CALM factual data, if already downloaded")
    args = parser.parse_args()
    cached = ASSETS / "data" / "calm_fact.json"
    upstream = args.upstream or (cached if cached.is_file() else None)
    archived = read_json(OUTPUT / "summary.json")
    with TemporaryDirectory() as build:
        jev.prepare(build, upstream)
        manifest = read_json(Path(build) / "manifest.json")
    if sha256(canonical_json(manifest).encode()) != archived["manifest_sha256"]:
        raise ValueError("Reconstructed CALM sample differs from the API comparison archive")
    rows = manifest["rows"]
    pairs = {row["pair_id"] for row in rows}
    if len(pairs) != len(rows) or len(rows) != archived["pairs"]:
        raise ValueError("Invalid frozen CALM sample size")
    keys = set(product(pairs, VARIANTS, ORDERS, PROMPTS))
    local = local_cases(manifest, keys)
    apis = api_cases(manifest, keys, archived)
    metrics, diagnostics = statistics(rows, local | apis, apis)
    write_csv(OUTPUT / "matched_calm_metrics.csv", metrics)
    write_json(OUTPUT / "matched_calm_summary.json", {
        "manifest_sha256": archived["manifest_sha256"], "pair_ids": sorted(pairs),
        "sources": dict(Counter(row["source"] for row in rows)),
        "judgments_per_model": len(keys), "local_judgments": len(local) * len(keys),
        "api_judgments": len(apis) * len(keys), "local_models": list(local), "api_models": list(apis),
        "api_provenance": archived["providers"], "verdict_counts": diagnostics,
    })
    (ROOT / "report" / "api_calm_generated.tex").write_text(
        render_report(metrics, diagnostics, apis), encoding="utf-8"
    )
    print(f"Matched {len(local) + len(apis)} judges on {len(pairs)} CALM questions "
          f"({len(keys)} archived judgments per judge).")


if __name__ == "__main__":
    main()
