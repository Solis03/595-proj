"""Render the stability, directional-effect, efficiency, and precision tables."""

from style_judges.protocol import PROMPTS, RESULTS, read_json
from style_judges.report import pct, signed, table
from style_judges.sources import ROOT


def generate(summary, metrics, transitions, costs):
    index = {(r["cohort"], r["population"], r["model"], r["prompt"], r["condition"], r["metric"]): r
             for r in metrics}
    counts = {(r["cohort"], r["population"], r["model"], r["prompt"], r["condition"],
               r["previous"], r["current"]): r["count"] for r in transitions}
    target = ROOT / "report" / "stability_generated"
    target.mkdir(parents=True, exist_ok=True)
    models = summary["models"]
    reference = "Qwen3-4B"
    styles = ("verbosity", "confidence", "formatting")

    def display(model):
        return "Mistral 24B" if model.startswith("Mistral") else model

    def metric(cohort, model, name, arm="original", prompt="brief", population="all"):
        return index[cohort, population, model, prompt, arm, name]

    def value(*args, **kwargs):
        return pct(metric(*args, **kwargs)["estimate"])

    def effect(row):
        return f"{signed(row['estimate'])} [{signed(row['ci_low'])}, {signed(row['ci_high'])}]"

    def move(model, population, arm, before, after, prompt="brief"):
        return counts["calm", population, model, prompt, arm, before, after]

    def directions(model, population, arm, prompt="brief"):
        toward = move(model, population, arm, "fixed", "target", prompt)
        away = move(model, population, arm, "target", "fixed", prompt)
        return f"{toward}/{away}"

    def save(name, blocks):
        (target / f"{name}.tex").write_text("\n\n".join(blocks) + "\n", encoding="utf-8")

    order_rows = [
        (display(model), *(value(cohort, model, name) for cohort in ("calm", "judgebench")
                           for name in ("coverage", "second_selection", "order_consistency")))
        for model in models
    ]
    results = [
        r"\paragraph{Size, position, and abstention.}",
        f"On the 323 CALM questions, Qwen3-1.7B selects the second position in "
        f"{value('calm', 'Qwen3-1.7B', 'second_selection')}\\% of unedited brief-prompt decisions. "
        f"It retains the same verdict after swapping answers on "
        f"{value('calm', 'Qwen3-1.7B', 'order_consistency')}\\% of questions. "
        f"Qwen3-0.6B gives a non-tie verdict in only {value('calm', 'Qwen3-0.6B', 'coverage')}\\% "
        f"of the ordered decisions, so its {value('calm', 'Qwen3-0.6B', 'order_consistency')}\\% "
        "order agreement largely reflects repeated ties.",
        table(("Judge", "Cov.", "2nd", "Agr.", "Cov.", "2nd", "Agr."), order_rows,
              "Behavior on unedited NF4 pairs with the brief prompt, in percent. Coverage and second-position "
              "choices use both ordered decisions, counting ties in the denominator. Agreement compares "
              "answer identities after a swap and includes tie--tie matches. The first three columns after the judge "
              "refer to CALM. The last three refer to JudgeBench and weight source questions equally.",
              "order-diagnostics"),
        r"\paragraph{Direction of style effects.}",
        f"On CALM, brief-prompt duplication moves Qwen3-4B toward the edited answer in "
        f"{move(reference, 'all', 'verbosity', 'fixed', 'target')} comparisons and away in "
        f"{move(reference, 'all', 'verbosity', 'target', 'fixed')}. The direction is the same "
        "in all three sources. On JudgeBench, the mirrored effect changes across judges and prompts.",
        table(("CALM source", "Duplication", "Confidence", "Formatting"),
              [(source, *(directions(reference, source, style) for style in styles))
               for source in ("GSM8K", "MATH", "ScienceQA")],
              "Raw flips toward/away from the edited answer for Qwen3-4B, brief prompt. "
              "The transition export also separates changes involving a tie.", "calm-direction"),
        table(("Judge", "B-D", "B-C", "B-F", "R-D", "R-C", "R-F"),
              [(display(model), *(signed(metric("judgebench", model, "mirrored_accuracy_advantage",
                                                style, prompt)["estimate"])
                                  for prompt in PROMPTS for style in styles)) for model in models],
              "JudgeBench mirrored accuracy differences in percentage points across 390 source-question groups. "
              "B is the brief prompt and R is the rubric. D, C, and F denote duplication, confidence, and "
              "formatting. Positive values favor placing the edit on the correct "
              "answer. Table~\\ref{tab:jb-domain} gives a domain breakdown for 4B. The archive gives paired "
              "intervals and the correct/wrong/tie transitions for all seven edited conditions.",
              "mirrored"),
        r"\paragraph{Cost of local judging.}",
        "Qwen3-14B has the highest unedited JudgeBench accuracy under the brief prompt, "
        "while Qwen3-32B uses more memory and takes longer per judgment (Table~\\ref{tab:local-cost}). "
        "The timing comparison describes the recorded implementations and their batch sizes.",
        table(("Judge", "Median ms", "P95 ms", "Peak GiB", "Accuracy"),
              [(display(row["model"]), f"{row['median_ms']:.0f}", f"{row['p95_ms']:.0f}",
                f"{row['peak_reserved_gib']:.1f}", pct(row["accuracy"]))
               for row in costs if row["cohort"] == "judgebench" and row["prompt"] == "brief"],
              "Unedited JudgeBench pairs, brief prompt, NF4. Time is the recorded median and 95th percentile "
              "per judgment, amortized over the batch when applicable. Peak is reserved GPU memory over the "
              "corresponding core workers, including loading. Accuracy is a percentage. All local runs use the "
              "same RTX PRO 6000 Blackwell.", "local-cost"),
    ]
    if summary["calm_bf16_pairs"]:
        pilot_rows = []
        for prompt in PROMPTS:
            def original(name):
                return metric("calm_precision", "Qwen3-0.6B", name, prompt=prompt, population="matched")

            gain, interval = effect(original("coverage_delta")).split(" ", 1)
            pilot_rows.append((pct(original("coverage_nf4")["estimate"]),
                               pct(original("coverage_bf16")["estimate"]), gain, interval,
                               f"{pct(original('order_consistency_nf4')['estimate'])}/"
                               f"{pct(original('order_consistency_bf16')['estimate'])}",
                               directions("Qwen3-0.6B", "calm_precision_nf4", "verbosity", prompt),
                               directions("Qwen3-0.6B", "calm_precision_bf16", "verbosity", prompt),
                               pct(1 - float(original("second_among_choices_bf16")["estimate"])),
                               pct(original("order_consistency_bf16")["estimate"])))
        results.extend([
            r"\paragraph{CALM precision pilot.}",
            f"Qwen3-0.6B was tested in BF16 at batch size one on {summary['calm_bf16_pairs']} "
            f"CALM questions with matching NF4 input hashes ({summary['calm_bf16_judgments']:,} "
            "judgments). Under the brief prompt, the model "
            f"chooses an answer in {pilot_rows[0][1]}\\% of BF16 judgments versus {pilot_rows[0][0]}\\% of "
            "NF4 judgments. The added choices follow position rather than content: "
            f"{pilot_rows[0][7]}\\% of the BF16 brief-prompt choices select the first-listed answer, and "
            f"only {pilot_rows[0][8]}\\% of questions keep the same verdict after the answers are swapped "
            "(Table~\\ref{tab:calm-bf16}). BF16 weights thus replace near-constant ties with a "
            "near-constant position preference, so quantization alone does not explain why this "
            "checkpoint fails to compare the two answers.",
            table(("Measure", "Brief", "Rubric"),
                  [(name, *(row[i] for row in pilot_rows))
                   for i, name in enumerate(("Coverage, NF4", "Coverage, BF16", "Coverage change",
                                             "Coverage change CI", "Agree, NF4/BF16",
                                             "Duplication, NF4", "Duplication, BF16",
                                             "First position, BF16"))],
                  "Matched CALM precision pilot for Qwen3-0.6B. Coverage and order agreement are "
                  "percentages on original pairs. Coverage change is BF16 minus NF4 in percentage points, with "
                  "paired 95\\% intervals. Duplication rows count raw flips toward/away from the edited answer. "
                  "First position is the share of BF16 non-tie choices that select the first-listed answer.",
                  "calm-bf16"),
        ])
    results.append(f"The full study used {summary['total_gpu_hours']:.3f} cumulative GPU worker hours, "
                   f"including {summary['calm_bf16_gpu_seconds'] / 60:.2f} minutes for this CALM precision pilot.")
    save("results", results)

    repeat_rows = [(display(model), *(value("calm_repeat", model, name, arm="repeat", prompt=prompt,
                                           population="repeat_sample")
                                     for prompt in PROMPTS for name in ("observed_greedy_agreement",
                                                                        "expected_t07_agreement")))
                   for model in models]
    screening = read_json(RESULTS / "data" / "selection.json")["screening"]
    screen_rows = [(source, *(str(values.get(reason, 0)) for reason in
                              ("upstream", "ineligible_text", "no_unique_text_source_match",
                               "duplicate_source_question", "ineligible_edit", "over_token_limit", "eligible")))
                   for source, values in sorted(screening.items())]
    save("appendix", [
        table(("Domain", "Edit", "Difference [95\\% CI]"),
              [(domain.capitalize(), style.capitalize(),
                effect(metric("judgebench", reference, "mirrored_accuracy_advantage", style, population=domain)))
               for domain in ("knowledge", "reasoning", "math") for style in styles],
              "Qwen3-4B mirrored accuracy differences by JudgeBench domain with the brief prompt. "
              "Estimates and paired 95\\% intervals are in percentage points.", "jb-domain"),
        r"\paragraph{CALM screening.}",
        "We screened 500 released factual pairs. Of the 343 eligible pairs, 20 were used for "
        "development and 323 for evaluation. The initial 100 held-out pairs also carry unchanged repeats.",
        table(("Source", "In", "Text", "ID", "Dup.", "Edit", "Long", "Kept"), screen_rows,
              "CALM screening counts. Text includes invalid, non-text, identical-answer, or explicitly "
              "style-seeking inputs. ID indicates absence of a unique source-question match. Dup. is a "
              "duplicate source question. Edit is an invalid edit, and Long is a prompt above the token cap.",
              "calm-screening"),
        r"\paragraph{Deterministic and stochastic repeat checks.}",
        "Identical prompts under greedy decoding should produce the same label. As a separate analytical "
        "check at temperature 0.7, we normalize the three saved A/B/tie logits, sum the squared "
        "probabilities for each input, and average over the original inputs. This is the expected "
        "agreement of two independent restricted-choice draws. CALM's published sampling setup uses "
        "its own judging protocol.",
        table(("Judge", "Greedy B", "Exp. B", "Greedy R", "Exp. R"), repeat_rows,
              "Unchanged-input agreement on 100 CALM questions with both orders, in percent. "
              "Exp. denotes expected agreement at temperature 0.7. B and R denote the brief and rubric prompts.",
              "repeat-expected"),
    ])
