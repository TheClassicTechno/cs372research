"""Change the resampling unit without changing the within-scenario estimand."""
import json
import numpy as np
import pandas as pd
from rq1_clustered_stats import IN_PATH, SEED, stat_within


def estimate(df, n=10000):
    if df.groupby("scenario_id").quarter.nunique().ne(1).any() or df[["quarter","scenario_id","rho_bar","sharpe"]].isna().any().any():
        raise ValueError("Expected complete scenarios nested in quarters")
    values = df[["rho_bar","sharpe"]]
    xy = (values-values.groupby(df.scenario_id).transform("mean")).to_numpy()
    # Each draw keeps entire scenarios. Repeated copies have the same centered values.
    moments = np.column_stack((xy[:,0]**2,xy[:,1]**2,xy[:,0]*xy[:,1]))
    sums = pd.DataFrame(moments).groupby(df.quarter.to_numpy(),sort=False).sum().to_numpy()
    idx = np.random.default_rng(SEED).integers(len(sums),size=(n,len(sums)))
    xx, yy, cross = sums[idx].sum(axis=1).T
    if (xx*yy<=0).any():
        raise ValueError("Degenerate bootstrap replicate")
    return dict(quarters=len(sums),r=float(np.corrcoef(xy.T)[0,1]),
                ci95=np.quantile(cross/np.sqrt(xx*yy),[.025,.975]).tolist(),seed=SEED,draws=n)


if __name__=="__main__":
    print(json.dumps(estimate(pd.read_csv(IN_PATH)),indent=2))
