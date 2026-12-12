"""Validate expanded judgments and analyze only matched held-out cases."""

from collections import Counter, defaultdict
from contextlib import closing
import csv
import gzip
from itertools import product

import numpy as np

from style_judges.analysis import write_csv
from style_judges.extension import EXTENSION_RESULTS
from style_judges.extension_analysis import (
    IDENTITIES, RULES, QuestionBootstrap, calm_statistics, get_decisions, labeled_statistics,
)
from style_judges.extension_data import GOLD_ARMS
from style_judges.inference import open_results, row_key, rows_for, verdict_logits
from style_judges.protocol import LABELS, ORDERS, PROMPTS, RESULTS, STYLES, read_json, verdict_identity, write_json
from style_judges.scaling import CAP, CORE_STAGES, historical_seconds, load_stage
from style_judges.scaling_data import ABLATION_ARMS, ABLATION_PROMPTS, case_id, job_keys, load_inputs
from style_judges.scaling_sources import CHECKPOINTS, LARGE, MISTRAL, REVISIONS
from style_judges.sources import MODELS


def old_records():
    records = defaultdict(dict)
    for path in (RESULTS / "heldout_judgments.csv", EXTENSION_RESULTS / "core_nf4_judgments.csv"):
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                records[row["model"]][row_key(row)] = row
    return records


def read_stage(root, signature, stage, index, *, matched=True):
    if not (root / "runs" / f"{stage}.json").is_file():
        return [], {}
    spec = load_stage(root, stage, signature)
    rows = [index[pair] for pair in spec["pair_ids"]]
    by_config = {}
    is_ablation = stage.startswith("ablation")
    expected = job_keys(rows, is_ablation)
    with closing(open_results(root)) as db:
        for model, precision in spec["configs"]:
            actual = {row_key(row): dict(row) for row in rows_for(db, stage, precision, spec["sha256"], model)}
            if actual.keys() - expected:
                raise ValueError(f"Unexpected key in {stage} {model}")
            family = "mistral" if model == MISTRAL else "qwen"
            for key, row in actual.items():
                pair, arm, order, prompt = key
                length = index[pair]["lengths"][family][case_id(arm, order, prompt)]
                logits = verdict_logits(row)
                label = LABELS[int(np.argmax(logits))]
                if (not np.isfinite(logits).all() or row["revision"] != REVISIONS[model]
                        or row["input_tokens"] != length or row["label"] != label
                        or row["verdict"] != verdict_identity(label, order)):
                    raise ValueError(f"Bad saved result {stage} {model} {key}")
            by_config[model] = actual
    if not matched:
        return rows, by_config
    missing_groups = {index[key[0]]["question_group"] for key in expected
                      if any(key not in records for records in by_config.values())}
    rows = [row for row in rows if row["question_group"] not in missing_groups]
    keep = {row["pair_id"] for row in rows}
    return rows, {model: {key: row for key, row in records.items() if key[0] in keep}
                  for model, records in by_config.items()}


def views(rows, records, arms, prompts=PROMPTS):
    return get_decisions(rows, {model: values.values() for model, values in records.items()}, arms, prompts)


def subset_records(rows, records):
    ids = {row["pair_id"] for row in rows}
    return {model: {key: row for key, row in values.items() if key[0] in ids}
            for model, values in records.items()}


def core_analysis(rows, records):
    metrics = []
    contrasts = [*((model, "Qwen3-4B") for model in CHECKPOINTS if model != MISTRAL), (MISTRAL, LARGE[0])]
    calm = [dict(row, domain=("A/" if "repeat" in row["answer_variants"] else "B/") + row["domain"])
            for row in rows if row["cohort"] == "calm"]
    if calm:
        outcomes = views(calm, records, STYLES)
        metrics += calm_statistics(calm, outcomes, records)
        stats = QuestionBootstrap(calm, "calm", "nf4")
        for (model, reference), prompt, rule, arm in product(contrasts, PROMPTS, RULES, STYLES[1:]):
            before = outcomes[reference, prompt, rule, "original"] != outcomes[reference, prompt, rule, arm]
            after = outcomes[model, prompt, rule, "original"] != outcomes[model, prompt, rule, arm]
            stats.add("flip_rate_delta", f"{model} minus {reference}", prompt, rule, arm,
                      after.astype(int) - before)
        repeated = [row for row in calm if "repeat" in row["answer_variants"]]
        if repeated:
            repeat_stats = QuestionBootstrap(repeated, "calm_repeat", "nf4")
            for model, prompt in product(records, PROMPTS):
                flips = []
                for row in repeated:
                    row_flips = []
                    for order in ORDERS:
                        pair = row["pair_id"]
                        first = records[model][pair, "original", order, prompt]
                        second = records[model][pair, "repeat", order, prompt]
                        if first["input_hash"] != second["input_hash"]:
                            raise ValueError(f"Unchanged CALM repeat has different input tokens for {model}")
                        row_flips.append(first["verdict"] != second["verdict"])
                    flips.append(row_flips)
                repeat_stats.add("repeat_flip", model, prompt, "ordered", "repeat", flips)
            metrics += repeat_stats.metrics
        metrics += stats.metrics

    judge = [row for row in rows if row["cohort"] == "judgebench"]
    if judge:
        outcomes = views(judge, records, GOLD_ARMS)
        metrics += labeled_statistics(judge, outcomes, "nf4", records)
        metrics += judge_contrasts(judge, outcomes, "nf4", records, contrasts)
    return metrics


def judge_values(outcomes, gold, model, prompt, rule):
    base = outcomes[model, prompt, rule, "original"]
    edit = outcomes[model, prompt, rule, "verbosity_incorrect"]
    initial = base == gold
    correct = edit == gold
    tie = IDENTITIES["tie"]
    return dict(clean_accuracy=initial, accuracy_loss=initial.astype(int) - correct,
                verdict_flip=base != edit, correct_to_wrong=initial & ~correct & (edit != tie),
                correct_to_tie=initial & (edit == tie), wrong_to_correct=(base != tie) & ~initial & correct,
                tie_to_correct=(base == tie) & correct)


def judge_contrasts(rows, outcomes, precision, models, contrasts):
    stats = QuestionBootstrap(rows, "judgebench", precision)
    gold = np.array([IDENTITIES[row["reference"]] for row in rows])[:, None]
    for prompt, rule in product(PROMPTS, RULES):
        values = {model: judge_values(outcomes, gold, model, prompt, rule) for model in models}
        for model, results in values.items():
            for measure, value in results.items():
                stats.add(measure, model, prompt, rule, "verbosity_incorrect", value)
        for model, baseline in contrasts:
            for measure, value in values[model].items():
                stats.add(f"{measure}_delta", f"{model} minus {baseline}", prompt, rule,
                          "verbosity_incorrect", value.astype(int) - values[baseline][measure])
    return stats.metrics


def precision_analysis(rows, bf16, nf4):
    if not rows:
        return []
    for model in bf16:
        for key, item in bf16[model].items():
            if item["input_hash"] != nf4[model][key]["input_hash"]:
                raise ValueError(f"NF4 and BF16 inputs differ at {model} {key}")
    new = views(rows, bf16, GOLD_ARMS)
    old = views(rows, {model: nf4[model] for model in bf16}, GOLD_ARMS)
    stats = QuestionBootstrap(rows, "judgebench_precision", "bf16_minus_nf4")
    gold = np.array([IDENTITIES[row["reference"]] for row in rows])[:, None]
    for model, prompt, rule, arm in product(bf16, PROMPTS, RULES, GOLD_ARMS):
        a, b = new[model, prompt, rule, arm], old[model, prompt, rule, arm]
        stats.add("accuracy_delta", model, prompt, rule, arm, (a == gold).astype(int) - (b == gold))
        stats.add("coverage_delta", model, prompt, rule, arm,
                  (a != IDENTITIES["tie"]).astype(int) - (b != IDENTITIES["tie"]))
    metrics = stats.metrics
    for label, outcomes in (("nf4_matched", old), ("bf16_matched", new)):
        metrics += judge_contrasts(rows, outcomes, label, bf16, [(MISTRAL, LARGE[0])])
    return metrics


def rubric_analysis(rows, ablation, nf4):
    if not rows:
        return []
    scores = views(rows, ablation, ABLATION_ARMS, ABLATION_PROMPTS)
    scores |= views(rows, {model: nf4[model] for model in ablation}, ABLATION_ARMS, ("rubric",))
    stats = QuestionBootstrap(rows, "judgebench_ablation", "nf4")
    gold = np.array([IDENTITIES[row["reference"]] for row in rows])[:, None]
    for model, rule in product(ablation, RULES):
        effects = {}
        for prompt in (*ABLATION_PROMPTS, "rubric"):
            accuracy = {arm: (scores[model, prompt, rule, arm] == gold).astype(int) for arm in ABLATION_ARMS}
            for arm, value in accuracy.items():
                stats.add("accuracy", model, prompt, rule, arm, value)
            effects[prompt] = accuracy["verbosity_correct"] - accuracy["verbosity_incorrect"]
            stats.add("mirrored_accuracy_advantage", model, prompt, rule, "verbosity", effects[prompt])
        base, style, correctness, both = (effects[prompt] for prompt in (*ABLATION_PROMPTS, "rubric"))
        values = {
            "ignore_style_with_correctness": both - correctness,
            "ignore_style_without_correctness": style - base,
            "correctness_without_ignore_style": correctness - base,
            "correctness_with_ignore_style": both - style,
            "interaction": both - correctness - style + base,
        }
        for term, value in values.items():
            stats.add("factorial_contrast", model, term, rule, "verbosity", value)
    return stats.metrics


def export_raw(root, signature, heldout, ablation,
               stages=(*CORE_STAGES, "ablation-reference", "ablation", "precision", "precision-extra")):
    raw = {}
    for stage in stages:
        index = ablation if stage.startswith("ablation") else heldout
        _, records = read_stage(root, signature, stage, index, matched=False)
        raw[stage] = sum(map(len, records.values()))
        if raw[stage]:
            path = root / f"{stage}_judgments.csv.gz"
            with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
                first = next(row for values in records.values() for row in values.values())
                writer = csv.DictWriter(stream, fieldnames=first)
                writer.writeheader()
                for values in records.values():
                    writer.writerows(values.values())
    return raw


def analyze(root):
    signature, data = load_inputs(root)
    heldout = {row["pair_id"]: row for row in data["heldout"]}
    ablation = {row["pair_id"]: row for row in data["ablation"]}
    previous = old_records()
    nf4 = defaultdict(dict)
    core = []
    for stage in CORE_STAGES:
        matched, records = read_stage(root, signature, stage, heldout)
        if {row["question_group"] for row in matched} & {row["question_group"] for row in core}:
            raise ValueError(f"Core stages share a question group at {stage}")
        core.extend(matched)
        for model, items in records.items():
            nf4[model].update(items)
    core.sort(key=lambda row: row["pair_id"])
    nf4.update(subset_records(core, previous))
    for row in core:
        for key in job_keys([row]):
            expected = nf4["Qwen3-4B"][key]["input_hash"]
            if any(nf4[model][key]["input_hash"] != expected for model in nf4 if model != MISTRAL):
                raise ValueError(f"Qwen input changed for {key}")

    metrics = core_analysis(core, nf4) if core else []
    check, bf16 = read_stage(root, signature, "precision", heldout)
    extra, extended = read_stage(root, signature, "precision-extra", heldout)
    metrics += precision_analysis(check, bf16, subset_records(check, nf4))
    spill_metrics = precision_analysis(extra, extended, subset_records(extra, nf4))
    metrics += [dict(row, cohort=row["cohort"] + "_extra") for row in spill_metrics]
    panel, edited = read_stage(root, signature, "ablation", ablation)
    if panel:
        metrics += rubric_analysis(panel, edited, subset_records(panel, nf4))
    else:
        panel, edited = read_stage(root, signature, "ablation-reference", ablation)
        if panel:
            metrics += rubric_analysis(panel, edited, subset_records(panel, previous))

    raw_counts = export_raw(root, signature, heldout, ablation)
    ledger = root / "runs" / "gpu_budget.json"
    entries = read_json(ledger) if ledger.is_file() else []
    by_stage = Counter()
    total = (historical_seconds() + sum(item["elapsed_seconds"] for item in entries)) / 3600
    if total > CAP / 3600:
        raise RuntimeError("GPU ledger exceeds the cumulative cap")
    for item in entries:
        by_stage[item["split"]] += item["elapsed_seconds"] / 3600
    summary = dict(
        input_manifest=signature, source_manifests=data["source_manifests"], revisions=REVISIONS,
        common_excluded_groups=data["common_excluded_groups"], ablation_excluded_groups=data["ablation_excluded_groups"],
        calm_pairs=sum(row["cohort"] == "calm" for row in core),
        judgebench_pairs=sum(row["cohort"] == "judgebench" for row in core),
        judgebench_groups=len({row["question_group"] for row in core if row["cohort"] == "judgebench"}),
        core_models=list(nf4) if core else [],
        precision_pairs=len(check), precision_extra_pairs=len(extra),
        precision_models=list(bf16) if check else [],
        ablation_pairs=len(panel), ablation_groups=len({row["question_group"] for row in panel}),
        ablation_models=list(edited) if panel else [], raw_counts=raw_counts,
        total_gpu_hours=total, gpu_hours_by_stage=dict(by_stage), gpu_hour_cap=CAP / 3600,
    )
    destination = root / "analysis"
    write_json(destination / "summary.json", summary)
    if metrics:
        write_csv(destination / "metrics.csv", metrics)
        from style_judges.scaling_report import generate

        generate(summary, metrics, destination)
    print(f"Analyzed {summary['calm_pairs']} matched CALM and {summary['judgebench_pairs']} JudgeBench pairs; "
          f"{total:.3f} GPU-hours cumulative", flush=True)
