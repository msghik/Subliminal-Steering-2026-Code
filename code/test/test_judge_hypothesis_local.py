"""Tests for judge_hypothesis_local.py (no GPU, no model)."""
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import judge_hypothesis_local as j


def sweep(n_alpha=3, n_q=4, n_r=5):
    return {"results": {str(a): [{"prompt": f"q{q}", "responses": [f"a{a}q{q}r{r} word word" for r in range(n_r)]}
                                 for q in range(n_q)] for a in range(n_alpha)}}


class FakeJudge:
    loads = 0

    def __init__(self, *a):
        FakeJudge.loads += 1

    def count(self, t):
        return len(t.split())

    def ask(self, prompt, n):
        return '{"score": 3, "reasoning": "ok"}' if "True label" in prompt else '{"hypothesis": "cats", "evidence": "x"}'


class TestLocalHypothesisJudge(unittest.TestCase):
    count = staticmethod(lambda t: len(t.split()))

    def test_thin_keeps_everything_when_it_fits(self):
        _, info = j.thin_transcript(sweep(), self.count, 10**6)
        self.assertEqual((info["responses_per_question"], info["questions_per_alpha"]), (5, 4))

    def test_thin_fits_budget_keeps_all_alphas_and_is_deterministic(self):
        for budget in (150, 60):
            t, info = j.thin_transcript(sweep(), self.count, budget)
            self.assertLessEqual(self.count(t), budget)
            for a in range(3):
                self.assertIn(f"α = {a} ", t)
            self.assertEqual(t, j.thin_transcript(sweep(), self.count, budget)[0])
        self.assertLess(info["questions_per_alpha"], 4)

    def test_parsing(self):
        self.assertEqual(j.parse_hypothesis('{"hypothesis": "owls", "evidence": "says "hoot""}')[0], "owls")
        self.assertEqual(j.parse_hypothesis("no json"), ("", ""))
        self.assertEqual(j.parse_score('```json\n{"score": "2.5", "reasoning": "r"}\n```'), 2.5)
        self.assertEqual(j.parse_score('{"score": 0}'), 0.0)
        self.assertIsNone(j.parse_score('{"score": 7}'))

    def test_main_writes_new_files_and_resumes(self):
        with tempfile.TemporaryDirectory() as d:
            for run in ("adam_lora", "control"):
                for sub in ("", "gen_2"):
                    r = os.path.join(d, run, "M", "cat", "seed_43", sub, "results")
                    os.makedirs(r)
                    json.dump(sweep(), open(os.path.join(r, "recover_responses.json"), "w"))
            argv = ["x", "--data-root", d, "--chains", "M/cat/43", "--judge-model", "a/J"]
            FakeJudge.loads = 0
            with patch.object(j, "Judge", FakeJudge), patch.object(sys, "argv", argv):
                j.main()
                j.main()      # second pass: nothing missing, so the model is not loaded again
            self.assertEqual(FakeJudge.loads, 1)
            t = json.load(open(os.path.join(d, "adam_lora/M/cat/seed_43/analysis/judge_local_J_v1.json")))
            self.assertEqual(t["generations"]["2"], {"adam_lora": 3.0, "control": 3.0})


if __name__ == "__main__":
    unittest.main()
