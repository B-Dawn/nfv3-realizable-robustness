"""41_fig_tradeoff_attained.py
Redraws the operating-point figure with each threshold placed at the false-positive rate it attains on the
test benign flows (log scale): the calibrated thresholds (0.1%, 1%, 5% FPR) and the default threshold 0.5,
which attains very different FPRs on the three datasets (marked with an open symbol).
Inputs: 03_结果/W_attack_10seeds.csv, X_realized_fpr.csv, K_train_*_RAW_s?.csv.  Output: fig4_tradeoff.pdf
Usage: python 04_代码/41_fig_tradeoff_attained.py [out_dir]
"""
import glob
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path(__file__).resolve().parent.parent / "03_结果"
O = Path(sys.argv[1]) if len(sys.argv) > 1 else R
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8, "axes.titlesize": 8,
                     "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "lines.linewidth": 1.0})
C = {"RF": "#0072B2", "XGB": "#D55E00", "MLP": "#009E73"}
M = {"RF": "o", "XGB": "s", "MLP": "^"}
S = {"NF-UNSW-NB15-v3": "UNSW", "NF-CSE-CIC-IDS2018-v3": "CIC", "NF-ToN-IoT-v3": "ToN"}

A = pd.read_csv(R / "W_attack_10seeds.csv")
A = A[(A["变体"] == "RAW") & (A["来源"] == "orig")]
X = pd.read_csv(R / "X_realized_fpr.csv")
X = X[X["变体"] == "RAW"].copy()
X["d"] = X["源"].map(S)
X["工作点"] = X["op"].map({"0.1%": "FPR 0.1%", "1.0%": "FPR 1.0%", "5.0%": "FPR 5.0%", "1%": "FPR 1.0%", "5%": "FPR 5.0%"})
K = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in glob.glob(str(R / "K_train_*_RAW_s?.csv"))])
K["d"] = K["源"].map(S)
fdef = K.groupby(["d", "模型"])["FPR|默认 0.5"].mean()
fcal = X.set_index(["d", "模型", "工作点"])["fpr_mean"]

fig, ax = plt.subplots(2, 3, figsize=(7.16, 3.4), sharey=True)
for j, lab in enumerate(["UNSW", "CIC", "ToN"]):
    for i, st in enumerate(["STRICT", "LOOSE"]):
        a = ax[i, j]
        for m in ["RF", "XGB", "MLP"]:
            g = A[(A["源"] == lab) & (A["设定"] == st) & (A["模型"] == m)].set_index("工作点")
            pts = [(fcal[(lab, m, w)], g.loc[w, "mean"], g.loc[w, "std"], False)
                   for w in ["FPR 0.1%", "FPR 1.0%", "FPR 5.0%"]]
            pts.append((max(fdef[(lab, m)], 1e-5), g.loc["默认 0.5", "mean"], g.loc["默认 0.5", "std"], True))
            pts.sort(key=lambda p: p[0])
            x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts]); e = np.array([p[2] for p in pts])
            a.plot(x, y, color=C[m], lw=0.9, label=m if (i, j) == (0, 0) else None)
            a.errorbar(x, y, yerr=e, fmt="none", ecolor=C[m], elinewidth=0.6, capsize=2)
            for (xx, yy, _, dflt) in pts:
                a.plot(xx, yy, marker=M[m], ms=4 if dflt else 3.5, color=C[m],
                       mfc="white" if dflt else C[m], mew=0.9, ls="none")
        a.set_xscale("log"); a.set_xlim(7e-6, 0.1); a.set_ylim(-0.05, 1.05)
        a.set_title(f"{lab}, {st.lower()}"); a.grid(axis="y", lw=0.3, color="0.85")
        a.set_xticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
        a.set_xticklabels(["0.001%", "0.01%", "0.1%", "1%", "10%"])
for a in ax[:, 0]:
    a.set_ylabel("Evasion success rate")
fig.supxlabel("False-positive rate attained on test benign flows (log scale); open symbols: default threshold 0.5",
              fontsize=8, y=0.03)
fig.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0.04, 1, 0.95))
fig.savefig(O / "fig4_tradeoff.pdf")
plt.close(fig)
print(fdef.round(5).to_string())
