import json
import unittest
import numpy as np
import pandas as pd
import rq1_clustered_stats as stats


def validate(frame):
    if frame.duplicated(["scenario_id","ablation_id","condition"]).any():
        raise ValueError("Duplicate scenario within cell")
    if not np.isfinite(frame[["rho_bar","sharpe","total_return"]].to_numpy()).all():
        raise ValueError("Missing outcome")
    counts = frame.groupby("scenario_id").size()
    if len(counts)!=35 or not (counts==6).all() or set(frame.ablation_id)!={7,8,10} or set(frame.condition)!={"baseline","treatment"}:
        raise ValueError("Incomplete panel")


class Replay(unittest.TestCase):
    def test_incomplete(self):
        d = pd.read_csv(stats.IN_PATH)
        for bad in (d.iloc[1:],pd.concat([d,d.iloc[:1]]),d.assign(sharpe=np.nan)):
            with self.assertRaises(ValueError):
                validate(bad)

    def test_sharpe_changes(self):
        d = pd.read_csv(stats.IN_PATH)
        validate(d)
        for arm, mean, wins in [(7, .143233, 24), (8, .043854, 20), (10, -.088987, 15)]:
            pairs = d[d.ablation_id == arm].pivot(index="scenario_id", columns="condition", values="sharpe")
            delta = pairs.treatment - pairs.baseline
            self.assertAlmostEqual(delta.mean(), mean, places=5)
            self.assertEqual(int((delta > 0).sum()), wins)
            if arm == 7:
                self.assertAlmostEqual(delta.mean()/delta.sem(), 2.300245, places=5)

    def test_replay(self):
        d = pd.read_csv(stats.IN_PATH)
        validate(d)
        saved = json.loads(stats.OUT_PATH.read_text())["results"]
        replay = stats.run(d,np.random.default_rng(stats.SEED))["results"]
        for key,v in saved.items():
            for metric in ("r","ci95","ci90"):
                np.testing.assert_allclose(replay[key][metric],v[metric],atol=1e-10)
                np.testing.assert_allclose(replay[key]["quarter_cluster"][metric],v["quarter_cluster"][metric],atol=1e-10)


if __name__=="__main__":
    unittest.main()
