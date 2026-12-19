import unittest
import pandas as pd
from quarter_sensitivity import estimate, IN_PATH


class QuarterCheck(unittest.TestCase):
    def test_demean_by_scenario(self):
        # Large, opposite scenario offsets in the same quarter must cancel.
        d=pd.DataFrame(dict(quarter=[0,0,0,0,1,1],scenario_id=list("aabbcc"),
                            rho_bar=[1,2,20,21,3,4],sharpe=[20,21,1,2,6,7]))
        r=estimate(d,100)
        self.assertAlmostEqual(r["r"],1)
        self.assertEqual(r["ci95"],[1,1])
        d.loc[0,"quarter"]=1
        with self.assertRaises(ValueError):
            estimate(d,100)

    def test_panel(self):
        d=pd.read_csv(IN_PATH)
        self.assertAlmostEqual(estimate(d)["r"],-.021804571840679698)


if __name__=="__main__":
    unittest.main()
