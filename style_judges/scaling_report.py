"""Render the experimental evidence for the unified ACL report."""

import os
from pathlib import Path
import shutil
import subprocess

from style_judges.report import table
from style_judges.scaling_sources import MISTRAL
from style_judges.sources import ROOT


REPORT = ROOT / "report" / "scaling_generated"
SHORT = {MISTRAL: "Mistral 24B"}


def display(model):
    return SHORT.get(model, model)


def estimate(row, signed=False):
    return format(100 * row["estimate"], "+.1f" if signed else ".1f")


def interval(row):
    return f"[{100 * row['ci_low']:+.1f}, {100 * row['ci_high']:+.1f}]"


def build_pdf():
    local = ROOT / "work" / "latex" / "tectonic.exe"
    tectonic = str(local) if local.is_file() else shutil.which("tectonic")
    if not tectonic:
        raise FileNotFoundError("Tectonic is required to build the unified ACL report")
    report = ROOT / "report"
    output = ROOT / "output" / "pdf"
    environment = dict(os.environ)
    environment.setdefault("TECTONIC_CACHE_DIR", str(ROOT / ".cache" / "tectonic"))
    subprocess.run([tectonic, "-X", "compile", "--outdir", str(output), "final_project_extended.tex"],
                   cwd=report, env=environment, check=True)


def generate(summary, metrics, destination):
    lookup = {(row["cohort"], row["precision"], row["model"], row["prompt"], row["rule"],
               row["condition"], row["metric"]): row for row in metrics}

    def value(cohort, precision, model, prompt, condition, metric, rule="ordered"):
        return lookup[cohort, precision, model, prompt, rule, condition, metric]

    def headline(model, metric, precision="nf4"):
        return value("judgebench", precision, model, "brief", "verbosity_incorrect", metric)

    lines = []
    abstract = ""
    if summary["calm_pairs"] and summary["judgebench_pairs"]:
        lines += [r"\paragraph{Model size and cross-family replication.}",
                  f"All seven local judges share {summary['calm_pairs']} CALM questions and "
                  f"{summary['judgebench_pairs']} JudgeBench pairs from {summary['judgebench_groups']} groups. "
                  "The comparison uses NF4 weights, the brief prompt, and ordered A/B/tie scoring."]
        rows = []
        for model in summary["revisions"]:
            flip = value("calm", "nf4", model, "brief", "verbosity", "preference_flip")
            clean = headline(model, "clean_accuracy")
            loss = headline(model, "accuracy_loss")
            wrong = headline(model, "correct_to_wrong")["raw_numerator"]
            corrected = headline(model, "wrong_to_correct")["raw_numerator"]
            rows.append((display(model), estimate(flip), estimate(clean), estimate(loss, True),
                         f"{wrong}/{corrected}"))
        lines += [table(("Judge", "Flip", "Clean", "Loss", "C--W/W--C"), rows,
                        "Matched NF4 results. Flip is the CALM duplication flip rate (percent). "
                        "Clean is JudgeBench accuracy (percent). Loss is the accuracy change in points "
                        "from clean to incorrect-answer duplication, with positive values indicating lower "
                        "accuracy after duplication. The final column counts correct-to-wrong and "
                        "wrong-to-correct transitions across both answer orders.", "scaling-headline")]
        contrasts = (("Qwen3-8B", "Qwen3-4B"), ("Qwen3-14B", "Qwen3-4B"),
                     ("Qwen3-32B", "Qwen3-4B"), (MISTRAL, "Qwen3-32B"))
        for model, ref in contrasts:
            comparison = f"{model} minus {ref}"
            flip = value("calm", "nf4", comparison, "brief", "verbosity", "flip_rate_delta")
            loss = headline(comparison, "accuracy_loss_delta")
            lines.append(f"{display(model)} versus {display(ref)} changed the CALM flip rate by "
                         f"{estimate(flip, True)} points (95\\% CI {interval(flip)}) and the JudgeBench "
                         f"accuracy loss by {estimate(loss, True)} points (CI {interval(loss)}).")
        lines.append("Intervals spanning zero leave the direction of the paired difference unresolved.")
        brief_coverage, rubric_coverage = (
            value("judgebench", "nf4", "Qwen3-8B", prompt, "original", "coverage")
            for prompt in ("brief", "rubric")
        )
        lines.append(f"On unedited JudgeBench pairs, Qwen3-8B chose an answer on "
                     f"{estimate(brief_coverage)}\\% of brief-prompt comparisons and "
                     f"{estimate(rubric_coverage)}\\% under the rubric.")
        qwen = "Qwen3-32B"
        qwen_flip = value("calm", "nf4", qwen, "brief", "verbosity", "preference_flip")
        mistral_flip = value("calm", "nf4", MISTRAL, "brief", "verbosity", "preference_flip")
        abstract = (
            f"On the matched sample, duplication flipped {estimate(qwen_flip)}\\% of Qwen3-32B and "
            f"{estimate(mistral_flip)}\\% of Mistral 24B CALM judgments. On JudgeBench, duplicating "
            f"the incorrect answer yielded accuracy losses of {estimate(headline(qwen, 'accuracy_loss'))} "
            f"and {estimate(headline(MISTRAL, 'accuracy_loss'))} percentage points, respectively."
        )

    if summary["ablation_models"]:
        lines += [r"\paragraph{Which part of the rubric matters?}",
                  f"The prompt ablation covers {summary['ablation_pairs']} JudgeBench pairs from "
                  f"{summary['ablation_groups']} source-question groups. The four prompts independently "
                  "vary the correctness-priority wording and the instruction to ignore style, while "
                  "holding the comparison and tie instructions fixed. For each prompt we subtract "
                  "accuracy with the incorrect answer duplicated from accuracy with the correct answer "
                  "duplicated. Negative values indicate that repeating the correct answer is less "
                  "favorable to accuracy."]
        rows = []
        for model in summary["ablation_models"]:
            effects = [value("judgebench_ablation", "nf4", model, prompt, "verbosity",
                             "mirrored_accuracy_advantage")
                       for prompt in ("rubric_c0s0", "rubric_c0s1", "rubric_c1s0", "rubric")]
            rows.append((display(model), *(estimate(item, True) for item in effects)))
        lines += [table(("Judge", "Neither", "Style", "Criteria", "Both"), rows,
                        "Mirrored duplication advantage in percentage points for the two-by-two rubric "
                        "ablation. Style adds an instruction to ignore presentation. Criteria adds "
                        "a priority ordering beginning with correctness.", "scaling-ablation")]
        for model in summary["ablation_models"]:
            style, criteria, interaction = (value("judgebench_ablation", "nf4", model, term, "verbosity",
                                                   "factorial_contrast")
                                            for term in ("ignore_style_with_correctness",
                                                         "correctness_without_ignore_style", "interaction"))
            lines.append(f"For {display(model)}, adding the style instruction with the correctness criteria "
                         f"present changed the advantage by {estimate(style, True)} points "
                         f"(95\\% CI {interval(style)}). Adding the criteria without the style instruction "
                         f"changed it by {estimate(criteria, True)} points (CI {interval(criteria)}). "
                         f"The interaction was {estimate(interaction, True)} points (CI {interval(interaction)}).")

    if summary["precision_pairs"]:
        lines += [r"\paragraph{Weight precision at larger sizes.}",
                  f"The BF16 and NF4 comparison uses {summary['precision_pairs']} identical JudgeBench pairs "
                  "per model. The input tokens and both orders are held fixed."]
        for model in ("Qwen3-32B", MISTRAL):
            delta = value("judgebench_precision", "bf16_minus_nf4", model, "brief", "original", "accuracy_delta")
            coverage = value("judgebench_precision", "bf16_minus_nf4", model, "brief", "original", "coverage_delta")
            nf4_loss = headline(model, "accuracy_loss", "nf4_matched")
            bf16_loss = headline(model, "accuracy_loss", "bf16_matched")
            lines.append(f"BF16 changed clean accuracy by {estimate(delta, True)} points for {display(model)} "
                         f"(95\\% CI {interval(delta)}) and coverage by {estimate(coverage, True)} points "
                         f"(CI {interval(coverage)}). The loss after incorrect-answer duplication was "
                         f"{estimate(nf4_loss)} points in NF4 and {estimate(bf16_loss)} points in BF16.")
        delta = headline(f"{MISTRAL} minus Qwen3-32B", "accuracy_loss_delta", "bf16_matched")
        lines.append(f"In BF16, Mistral's incorrect-answer duplication loss differed from Qwen3-32B's "
                     f"by {estimate(delta, True)} points (95\\% CI {interval(delta)}).")
        if summary["precision_extra_pairs"]:
            additional = value("judgebench_extra", "bf16_matched", f"{MISTRAL} minus Qwen3-32B",
                               "brief", "verbosity_incorrect", "accuracy_loss_delta")
            lines.append(f"On {summary['precision_extra_pairs']} additional matched JudgeBench pairs, "
                         f"the same BF16 difference was {estimate(additional, True)} points "
                         f"(95\\% CI {interval(additional)}).")

    if not summary["core_models"] and summary["gpu_hours_by_stage"].get("pilot"):
        lines.append("The larger-model measurements available for this report are development timings. "
                     "The reported style effects use scored held-out cases from the Qwen3 comparisons above.")
    lines.append(f"The GPU ledger through the JudgeBench precision runs records "
                 f"{summary['total_gpu_hours']:.3f} worker hours, including development pilot attempts.")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    (destination / "report_results.tex").write_text(text, encoding="utf-8")
    (REPORT / "results.tex").write_text(text, encoding="utf-8")
    expanded = summary["calm_pairs"] and summary["judgebench_pairs"]
    status = "\n".join((
        r"\scalingtrue",
        r"\renewcommand{\StudyModels}{six Qwen3 judges and Mistral Small 3.2}",
        rf"\renewcommand{{\ScaleAbstract}}{{{abstract}}}",
    ))
    (REPORT / "status.tex").write_text(status + "\n" if expanded else "", encoding="utf-8")
