import unittest
from unittest.mock import patch
from repeat_results import contrasts, ci, distance
from numeric_mask import cases
from prospective import freeze


class Followup(unittest.TestCase):
    def test_effect(self):
        x=contrasts(dict(neutral=0,trigger=1,cap=2,cap2=2,both=4))
        self.assertEqual(x,dict(primary=2,warning=1,limit=2,duplicate=0,interaction=1))
        self.assertEqual(ci([2]*35),[2,2,2])
        self.assertEqual(distance([{"a":1}]*2,[{"b":1}]*2),1)

    def test_mask(self):
        rows=list(cases())
        self.assertEqual(len(rows),35)
        for s,t,order,p in rows:
            self.assertIn(t,order)
            self.assertNotRegex(p,r"\d{4}-|\$|TICKER:|\[L1-")

    @patch("prospective.ask",return_value={"weights":{"A":60,"B":40}})
    def test_forward(self,ask):
        row=freeze([{"X":[2,3,4],"Y":[1,2,3]}])[0]
        self.assertEqual(ask.call_count,8)
        for w in row.values():
            self.assertEqual(sorted(w.values()),[.4,.6])
