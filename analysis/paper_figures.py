"""Build the conference figures without overwriting the workshop originals."""
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import make_crit_scatter_figure as scatter
import make_effect_figure as effects
from selection import panel, weight, analyze

OUT = scatter.REPO / "icml2027"


def choices(data):
    rows = []
    for _, g in data.groupby("scenario_id"):
        scores = g.sharpe.to_numpy()
        orig, new = weight(g.rho_bar), weight(g.fresh)
        rows.append([orig @ scores - scores.mean(), new @ scores - scores.mean(),
                     np.array_equal(orig, new)])
    return np.array(sorted(rows)).T


def main():
    mpl.rcParams.update({"pdf.fonttype": 42, "pdf.use14corefonts": False})
    for module in (scatter, effects):
        module.OUT = OUT / module.OUT.name
        module.main()
    x = panel()
    old, new, same = choices(x)
    expected = analyze(x)
    assert same.sum() == expected["same"]
    assert (old > 0).sum() == expected["positive"]
    np.testing.assert_allclose([old.mean(), new.mean()],
        [expected["by_scenario"][k][0] for k in ("sharpe", "fresh_sharpe")])
    fig, ax = plt.subplots(figsize=(7, 2.3))
    i = np.arange(1, len(old)+1)
    ax.axhline(0, color="0.35", lw=.8)
    ax.vlines(i, old, new, colors="0.60", lw=1.2)
    ax.scatter(i, old, s=23, color="#17496B", label="Original choice", zorder=3)
    j = same == 0
    ax.scatter(i[j], new[j], marker="D", facecolors="white", edgecolors="#A4400C",
               s=24, label="Changed choice after rescoring", zorder=4)
    ax.set(xticks=[1,5,10,15,20,25,30,35], xlim=(0,36),
           xlabel="Scenario rank by original gain", ylabel="Sharpe gain over uniform")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.spines[["top","right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "choice.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
