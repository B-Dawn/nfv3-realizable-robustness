"""
39_bootstrap_ci.py
关键结论的 95% 置信区间：两级 bootstrap（先对 10 个种子有放回抽样，再在每个被抽中的种子内对攻击流有放回抽样）。
同一批流上的比较（不同工作点、STRICT 与 LOOSE）为配对比较：两侧使用同一组流索引。
不同模型之间（有/无 TTL）按种子编号配对、各自在种子内重抽流。
只有种子级结果的比较（LOOSE 对 LOOSE_R）用种子级配对 bootstrap。
输入：03_结果/F_perflow_*.csv（38 脚本）、L_formal / R_real（种子级）
输出：03_结果/G_ci_main.csv（表 5 各单元，1% FPR）、G_ci_contrasts.csv（正文对比）
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "03_结果"
B = 4000
rng = np.random.default_rng(20261220)
S = {"NF-UNSW-NB15-v3": "UNSW", "NF-CSE-CIC-IDS2018-v3": "CIC", "NF-ToN-IoT-v3": "ToN"}

f = pd.concat([pd.read_csv(x, encoding="utf-8-sig") for x in glob.glob(str(RES / "F_perflow_*.csv"))])
f["变体"] = f["变体"].fillna("RAW") if "变体" in f else "RAW"
f["ok"] = (f["最小成功代价"] <= 1 + 1e-12).astype(float)
ARR = {}
for (src, var, m, sd, st, op), g in f.groupby(["源", "变体", "模型", "种子", "设定", "工作点"], sort=False):
    ARR[(S[src], var, m, sd, st, op)] = g["ok"].to_numpy()
SEEDS = sorted(f["种子"].unique())


def boot(arms, weights):
    """arms: list of (data, var, model, setting, op)；同一 (data,var,model) 的臂共用流索引。返回 Σ w·mean 的点估计与 CI。"""
    def stat(seed_idx, flow_idx):
        tot = 0.0
        for (dk, var, m, st, op), w in zip(arms, weights):
            vals = []
            for k, sd in enumerate(seed_idx):
                a = ARR[(dk, var, m, sd, st, op)]
                idx = flow_idx[k].get((dk, var, m, sd))
                vals.append(a.mean() if idx is None else a[idx].mean())
            tot += w * np.mean(vals)
        return tot
    point = stat(SEEDS, [{} for _ in SEEDS])
    reps = []
    groups = {(a[0], a[1], a[2]) for a in arms}
    for _ in range(B):
        si = rng.choice(SEEDS, size=len(SEEDS), replace=True)
        fi = []
        for sd in si:
            d = {}
            for (dk, var, m) in groups:
                n = len(ARR[(dk, var, m, sd, arms[0][3], arms[0][4])]) if (dk, var, m) == arms[0][:3] else \
                    len(next(ARR[(dk, var, m, sd, a[3], a[4])] for a in arms if a[:3] == (dk, var, m)))
                d[(dk, var, m, sd)] = rng.integers(0, n, n)
            fi.append(d)
        reps.append(stat(si, fi))
    lo, hi = np.quantile(reps, [0.025, 0.975])
    return point, lo, hi


rows = []
for dk in ["UNSW", "CIC", "ToN"]:
    for m in ["RF", "XGB", "MLP"]:
        for st in ["STRICT", "LOOSE"]:
            p, lo, hi = boot([(dk, "RAW", m, st, "FPR 1.0%")], [1])
            rows.append({"数据": dk, "模型": m, "设定": st, "均值": p, "下限": lo, "上限": hi})
pd.DataFrame(rows).to_csv(RES / "G_ci_main.csv", index=False, encoding="utf-8-sig")

C = [
    ("CIC RF STRICT: 0.1% − 1% FPR", [("CIC", "RAW", "RF", "STRICT", "FPR 0.1%"), ("CIC", "RAW", "RF", "STRICT", "FPR 1.0%")]),
    ("CIC RF STRICT: default − 1% FPR", [("CIC", "RAW", "RF", "STRICT", "默认 0.5"), ("CIC", "RAW", "RF", "STRICT", "FPR 1.0%")]),
    ("ToN RF STRICT: 1% FPR − default", [("ToN", "RAW", "RF", "STRICT", "FPR 1.0%"), ("ToN", "RAW", "RF", "STRICT", "默认 0.5")]),
    ("ToN RF STRICT: 1% − 5% FPR", [("ToN", "RAW", "RF", "STRICT", "FPR 1.0%"), ("ToN", "RAW", "RF", "STRICT", "FPR 5.0%")]),
    ("UNSW RF LOOSE: default − calibrated", [("UNSW", "RAW", "RF", "LOOSE", "默认 0.5"), ("UNSW", "RAW", "RF", "LOOSE", "FPR 1.0%")]),
    ("UNSW MLP: LOOSE − STRICT (1% FPR)", [("UNSW", "RAW", "MLP", "LOOSE", "FPR 1.0%"), ("UNSW", "RAW", "MLP", "STRICT", "FPR 1.0%")]),
    ("UNSW MLP LOOSE: with TTL − without TTL", [("UNSW", "RAW", "MLP", "LOOSE", "FPR 1.0%"), ("UNSW", "noTTL", "MLP", "LOOSE", "FPR 1.0%")]),
    ("UNSW XGB LOOSE: with TTL − without TTL", [("UNSW", "RAW", "XGB", "LOOSE", "FPR 1.0%"), ("UNSW", "noTTL", "XGB", "LOOSE", "FPR 1.0%")]),
    ("UNSW MLP STRICT: without TTL − with TTL", [("UNSW", "noTTL", "MLP", "STRICT", "FPR 1.0%"), ("UNSW", "RAW", "MLP", "STRICT", "FPR 1.0%")]),
]
crow = []
for name, arms in C:
    p, lo, hi = boot(arms, [1, -1])
    crow.append({"对比": name, "差值": p, "下限": lo, "上限": hi})
# 种子级：LOOSE 对 LOOSE_R
L = pd.concat([pd.read_csv(x, encoding="utf-8-sig") for x in glob.glob(str(RES / "L_formal_NF-UNSW-NB15-v3_RAW_s?.csv"))])
R = pd.concat([pd.read_csv(x, encoding="utf-8-sig") for x in glob.glob(str(RES / "R_real_NF-UNSW-NB15-v3_RAW_s?.csv"))])
for m in ["MLP", "XGB"]:
    a = L[(L["模型"] == m) & (L["设定"] == "LOOSE") & (L["工作点"] == "FPR 1.0%") & (L["代价上限"] == "≤1×")].set_index("种子")["分数型成功率"]
    b = R[(R["模型"] == m) & (R["设定"] == "LOOSE_R") & (R["工作点"] == "FPR 1.0%") & (R["代价上限"] == "≤1×")].set_index("种子")["分数型成功率"]
    d = (a - b.loc[a.index]).to_numpy()
    reps = [rng.choice(d, len(d)).mean() for _ in range(B)]
    crow.append({"对比": f"UNSW {m}: LOOSE − LOOSE_R (seed-level)", "差值": d.mean(),
                 "下限": np.quantile(reps, 0.025), "上限": np.quantile(reps, 0.975)})
out = pd.DataFrame(crow)
out.to_csv(RES / "G_ci_contrasts.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 200)
print(out.round(3).to_string(index=False))
print(pd.DataFrame(rows).round(3).to_string(index=False))
