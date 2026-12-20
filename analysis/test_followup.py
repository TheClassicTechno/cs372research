import os
from pathlib import Path
import unittest
from judge_transfer import split, evaluate, prepare, panel
from temporal_review import inspect
import json


class Transfer(unittest.TestCase):
    def test_split(self):
        base = "=== SYSTEM PROMPT ===\nscore\n=== USER PROMPT ===\n"
        self.assertEqual(split(base + "Wearables/Home/Accessories"), ("score", "Wearables/Home/Accessories"))
        for s in ("", "/home/example", "x@example.com", "daily_metrics_total_return_pct", base):
            with self.assertRaises(ValueError):
                split(base + s)

    def test_missing(self):
        with self.assertRaises(ValueError):
            evaluate(None, {"x": None}, {})

    @unittest.skipUnless(os.getenv("DEBATE_ARCHIVE"), "Needs private archive")
    def test_replay(self):
        x = panel()
        root = Path(os.environ["DEBATE_ARCHIVE"])
        items = prepare(root, x)
        values = {k: json.loads((root / run / "rounds/round_001/CRIT" / role / "response.txt").read_text())
                  for k, (run, role, _, _) in items.items()}
        result = evaluate(x, items, values)
        self.assertAlmostEqual(result["agreement_r"], 1.)
        self.assertAlmostEqual(result["gain_change"][0], 0.)
        self.assertEqual(result["same_top"], 35)
        report = inspect(root, x)
        self.assertEqual(report["proposal_prompts"], 56)
        self.assertEqual(report["omissions"]["2023Q1"]["scenarios"], 31)
