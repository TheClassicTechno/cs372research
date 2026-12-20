import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch
from pathlib import Path
import json
import controlled


class Replicates(unittest.TestCase):
    def test_cache_and_output_isolation(self):
        with TemporaryDirectory() as folder, patch.object(controlled, "system", return_value="role"), \
                patch.object(controlled, "blocks", return_value={"X": "data"}), \
                patch.object(controlled, "ask", return_value={"weights": {"X": 100}}) as ask:
            case = (1, "example", "memo", "test")
            def draw(i):
                ask.reset_mock()
                controlled.run(case, replicate=i, out_dir=folder)
                return [(call.args[1], call.args[2]) for call in ask.call_args_list]
            first, second = draw(1), draw(2)
            self.assertEqual(len(first), 16)
            self.assertEqual([p for p, t in first], [p for p, t in second])
            self.assertFalse(set(t for p, t in first) & set(t for p, t in second))
            saved = list(Path(folder).glob("*/*.json"))
            self.assertEqual({json.loads(p.read_text())["replicate"] for p in saved}, {1, 2})
            with self.assertRaises(FileExistsError):
                draw(1)
            ask.assert_not_called()
            with self.assertRaises(ValueError):
                draw(0)

    def test_duplicate_cap(self):
        with TemporaryDirectory() as folder, patch.object(controlled, "system", return_value="role"), \
                patch.object(controlled, "blocks", return_value={"X": "data"}), \
                patch.object(controlled, "ask", return_value={"weights": {"X": 100}}) as ask:
            controlled.run((0,"example","memo","test"), replicate=1, out_dir=folder, matched=True)
            calls = {c.args[2]: c.args[1] for c in ask.call_args_list}
            self.assertEqual(len(calls), 14)
            for tag in calls:
                if "-cap-" in tag:
                    self.assertEqual(calls[tag], calls[tag.replace("-cap-", "-cap2-")])
            self.assertEqual(sum("-cap2-" in tag for tag in calls), 2)
