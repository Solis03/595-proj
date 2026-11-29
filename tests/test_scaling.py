"""Test the matched design and GPU accounting without requiring large checkpoints."""

from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from style_judges.protocol import PROMPTS, read_json, write_json
from style_judges.scaling import (
    Budget, CAP, PILOT, PILOT_RECOVERY, choose_core, complete, load_stage, profile_path,
    record_stage, run_pilots, split_core,
)
from style_judges.scaling_data import ABLATION_PROMPTS, CORRECTNESS, IGNORE_STYLE, INSTRUCTIONS, job_keys
from style_judges.scaling_worker import pilot, same_scores


def pair(identifier, group, cohort="judgebench"):
    return dict(pair_id=identifier, question_group=group, cohort=cohort,
                domain="math", answer_variants={"original": ["a", "b"]})


class ScalingTests(unittest.TestCase):
    def test_ablation_changes_only_the_two_factors(self):
        self.assertEqual(INSTRUCTIONS["rubric"], PROMPTS["rubric"])
        for name, (criteria, style) in zip(ABLATION_PROMPTS, [(0, 0), (0, 1), (1, 0)], strict=True):
            prompt = INSTRUCTIONS[name]
            self.assertEqual(CORRECTNESS in prompt, bool(criteria))
            self.assertEqual(IGNORE_STYLE in prompt, bool(style))
            self.assertTrue(prompt.endswith(PROMPTS["rubric"].split("Treat the question")[1]))

    def test_budget_selection_keeps_whole_question_groups(self):
        calm = [pair(f"c{i}", f"c{i}", "calm") for i in range(323)]
        judge = [pair(f"j{i}-{answer}", f"j{i}") for i in range(390) for answer in ("a", "b")]
        forecast = Mock()
        forecast.predict.side_effect = lambda rows, blocks: len(rows)
        sample = choose_core(calm + judge, forecast, 623, ["j389-b"])
        self.assertEqual(len(sample), 623)
        self.assertIn("j389-a", {row["pair_id"] for row in sample})
        first, second = split_core(sample)
        self.assertFalse({row["question_group"] for row in first} & {row["question_group"] for row in second})
        self.assertEqual({row["pair_id"] for row in sample},
                         {row["pair_id"] for row in first + second})

    def test_worker_timeout_is_charged_and_prevents_over_budget_relaunch(self):
        with tempfile.TemporaryDirectory() as path, patch("style_judges.scaling.historical_seconds",
                                                        return_value=CAP - 16):
            root = Path(path)
            budget = Budget(root)
            process = Mock()
            process.pid = 12345
            process.wait.side_effect = [subprocess.TimeoutExpired("worker", 6), 124]
            process.poll.return_value = None
            context = Mock()
            context.__enter__ = Mock(return_value=process)
            context.__exit__ = Mock(return_value=False)
            with patch("style_judges.scaling.subprocess.Popen", return_value=context) as popen:
                with patch("style_judges.scaling.time.monotonic", side_effect=[0, 0, 6]):
                    with self.assertRaises(subprocess.TimeoutExpired):
                        budget.launch("test", "Qwen3-8B", "nf4", 100)
                with self.assertRaises(TimeoutError):
                    Budget(root).launch("test", "Qwen3-8B", "nf4", 100)
            process.kill.assert_called_once()
            popen.assert_called_once()
            self.assertEqual(read_json(budget.path)[0]["elapsed_seconds"], 6)

    def test_stage_persists_case_keys_for_resume(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            rows = [pair("p", "g")]
            spec = record_stage(root, "core-test", rows, (("Qwen3-8B", "nf4"),), "input")
            self.assertEqual(load_stage(root, "core-test", "input"), spec)
            self.assertEqual(len(job_keys(rows)), 4)
            self.assertFalse(complete(root, spec, rows, "Qwen3-8B", "nf4"))
            with self.assertRaises(RuntimeError):
                load_stage(root, "core-test", "other")

    def test_timed_out_pilot_uses_separate_capped_recovery(self):
        config = ("Qwen3-32B", "bf16")
        finished = ("Qwen3-8B", "nf4")
        budget = Mock(entries=[
            dict(split="pilot", model=config[0], precision=config[1], status="timeout",
                 elapsed_seconds=PILOT - 10),
            dict(split="pilot-recovery", model=config[0], precision=config[1], status="interrupted",
                 elapsed_seconds=40),
        ])
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            write_json(profile_path(root, *finished), {"bands": {"256": {}}})

            def recovered(stage, model, precision, allowance):
                write_json(profile_path(root, model, precision), {"bands": {"512": {}}})

            budget.launch.side_effect = recovered
            with patch("style_judges.scaling.PROFILES", (finished, config)), \
                 patch("style_judges.scaling.snapshot_ready", return_value=True):
                self.assertEqual(set(run_pilots(root, budget)), {finished, config})
            budget.launch.assert_called_once_with("pilot-recovery", *config, PILOT_RECOVERY - 40)

    def test_pilot_resumes_at_first_unfinished_band(self):
        config = ("Qwen3-32B", "bf16")
        sample = (10, "p", "original", "fixed_first", "brief")
        bands = {256: [sample], 512: [sample]}
        scorer = Mock()
        scorer.telemetry.return_value = {"load_seconds": 3}
        with tempfile.TemporaryDirectory() as path, \
             patch("style_judges.scaling_worker.bucket_jobs", return_value=bands), \
             patch("style_judges.scaling_worker.Scorer", return_value=scorer), \
             patch("style_judges.scaling_worker.batch_profile") as score:
            root = Path(path)
            result = profile_path(root, *config)
            data = {"development": [pair("p", "p")]}
            first = {"chosen": {"batch": 4}}
            second = {"chosen": {"batch": 1}}
            score.side_effect = [first, TimeoutError]
            with self.assertRaises(TimeoutError):
                pilot(root, *config, data, result, "manifest")
            score.reset_mock(side_effect=True)
            score.return_value = second
            pilot(root, *config, data, result, "manifest", recovery=True)
            score.assert_called_once()
            self.assertEqual(score.call_args.args[-1], (1,))
            self.assertEqual(len(score.call_args.args[1]), 8)
            self.assertEqual(read_json(result)["bands"], {"256": first, "512": second})

    def test_batch_parity_includes_forced_choice(self):
        self.assertTrue(same_scores([1.0, .9, 3], [1.01, .90, 3]))
        self.assertFalse(same_scores([1.0, .9, 3], [.90, 1.01, 3]))
