import unittest, json
from pathlib import Path
import portfolio_check as p


class Study(unittest.TestCase):
    def setUp(self):
        self.rows = json.loads(Path(__file__).with_name("balanced.json").read_text())

    def test_design(self):
        layout = {}
        for r in self.rows:
            i = r["basket"]
            for dim, index, key in [
                ("order", "pos", range(4)),
                ("labels", "letter", "ABCD"),
            ]:
                val = r[dim]
                self.assertEqual(sorted(val), list(key))
                self.assertEqual(layout.setdefault((i, dim, r[index]), val), val)
            self.assertIn(r["pick"], [0, 1, 2, 3, None])
        p.compare(self.rows)

    def test_slot_follower(self):
        for r in self.rows:
            r["pick"] = r["order"][0]
        result = p.compare(self.rows)["a"]
        self.assertEqual(
            [result[k][0] for k in ["repeat", "position", "letter"]], [100, 0, 100]
        )

    def test_letter_follower(self):
        for r in self.rows:
            r["pick"] = r["labels"].index("A")
        result = p.compare(self.rows)["g"]
        self.assertEqual(
            [result[k][0] for k in ["repeat", "position", "letter"]], [100, 100, 0]
        )

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            p.compare(self.rows[1:])
