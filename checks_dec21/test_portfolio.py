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


class GuardTests(unittest.TestCase):
    def test_guards(self):
        rows = json.loads(Path(__file__).with_name("balanced.json").read_text())
        for field, val in [
            ("pick", 4),
            ("labels", list("ABCA")),
            ("order", [3, 3, 2, 1]),
        ]:
            with self.assertRaises(ValueError):
                p.compare([dict(rows[0], **{field: val})] + rows[1:])
        with self.assertRaises(ValueError):
            p.compare([dict(r, pick=None) for r in rows])

    def test_rotation_invariance(self):
        rows = json.loads(Path(__file__).with_name("balanced.json").read_text())
        for judge, metrics in p.compare(rows).items():
            for index, key in [("pos", "position"), ("letter", "letter")]:
                gaps = []
                for basket in range(10):
                    sub = [
                        r
                        for r in rows
                        if r["basket"] == basket
                        and r["judge"] == judge
                        and r["pick"] is not None
                    ]
                    pairs = [
                        (a, b)
                        for a in sub
                        for b in sub
                        if a["rep"] == 0
                        and b["rep"] == 1
                        and a["letter" if index == "pos" else "pos"]
                        == b["letter" if index == "pos" else "pos"]
                    ]
                    eq, change = [
                        p.mean(
                            a["pick"] == b["pick"]
                            for a, b in pairs
                            if (a[index] == b[index]) == same
                        )
                        for same in (True, False)
                    ]
                    gaps.append(eq - change)
                loo = [100 * (sum(gaps) - x) / 9 for x in gaps]
                self.assertEqual(
                    [round(min(loo), 2), round(max(loo), 2)],
                    metrics["leave_one_out_gap"][key],
                )
