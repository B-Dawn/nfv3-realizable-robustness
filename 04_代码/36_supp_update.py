"""
36_supp_update.py
生成补充材料中需要按十个种子更新或新增的表格（LaTeX 片段）：
  S1–S3：完整攻击结果（十种子均值，分数型 / 判决型）
  S4–S5：UNSW 去 TTL 重训的检测与攻击（十种子）
  S17  ：强攻击复核（35 脚本）与原攻击对比
  S18  ：各名义工作点在测试集上实际达到的 FPR
用法：python 04_代码/36_supp_update.py <输出目录>
"""
import glob
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "03_结果"
OUT = Path(sys.argv[1])
DS = {"NF-UNSW-NB15-v3": "UNSW", "NF-CSE-CIC-IDS2018-v3": "CIC", "NF-ToN-IoT-v3": "ToN"}
MODELS = ["RF", "XGB", "MLP"]
OPS = ["FPR 0.1%", "FPR 1.0%", "FPR 5.0%", "默认 0.5"]
OPL = ["FPR 0.1\\%", "FPR 1\\%", "FPR 5\\%", "Default 0.5"]
ST = {"STRICT": "\\textsc{Strict}", "LOOSE": "\\textsc{Loose}"}


def rd(pat):
    return pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in sorted(glob.glob(str(RES / pat)))])


def box(title, label, colspec, header, rows, tabcolsep=None):
    s = ["\\par\\medskip\\noindent\\begin{minipage}{\\linewidth}\\centering\\scriptsize"
         + (f"\\setlength{{\\tabcolsep}}{{{tabcolsep}}}" if tabcolsep else "")
         + f"\\captionof{{table}}{{{title}}}\\label{{{label}}}",
         f"\\begin{{tabular}}{{{colspec}}}\\toprule {header}\\\\\\midrule"]
    s += rows
    s.append("\\bottomrule\\end{tabular}\\end{minipage}\\par\\medskip")
    return "\n".join(s)


L = rd("L_formal_*_RAW_s*.csv")
L = L[L["种子"].between(0, 9)]
blocks = {}
for cost, lab in [("≤0.1×", "0.1"), ("≤1×", "1"), ("≤10×", "10")]:
    g = L[L["代价上限"] == cost].groupby(["源", "模型", "设定", "工作点"])[["分数型成功率", "判决型成功率"]].mean()
    rows, first = [], True
    for ds, dl in DS.items():
        if not first:
            rows.append("\\midrule")
        first = False
        for m in MODELS:
            for st in ["STRICT", "LOOSE"]:
                cells = [f"{g.loc[(ds, m, st, o), '分数型成功率']:.3f} / {g.loc[(ds, m, st, o), '判决型成功率']:.3f}" for o in OPS]
                rows.append(f"{dl} & {m} & {ST[st]} & " + " & ".join(cells) + "\\\\")
    blocks[f"atk{lab}"] = box(f"Evasion Success Rate (Score-Based / Hard-Label), Cost Budget $\\bar{{c}}\\le{lab}$, Mean over Ten Seeds",
                              f"tab:s-atk-{lab}", "@{}lllcccc@{}", "Dataset & Model & Setting & " + " & ".join(OPL), rows, "3pt")

# S4–S5 去 TTL
K = pd.concat([rd("K_train_NF-UNSW-NB15-v3_RAW_s*.csv"), rd("K_train_NF-UNSW-NB15-v3_noTTL_s*.csv")])
kd = K.groupby(["变体", "模型"])[["AUROC", "TPR|FPR 1.0%"]].mean()
rows = [f"{'46 (with TTL)' if v == 'RAW' else '44 (no TTL)'} & {m} & {kd.loc[(v, m), 'AUROC']:.4f} & {kd.loc[(v, m), 'TPR|FPR 1.0%']:.4f}\\\\"
        for v in ["RAW", "noTTL"] for m in MODELS]
blocks["nottl_det"] = box("Detection on UNSW With and Without TTL (Mean over Ten Seeds)", "tab:s-nottl-det",
                          "@{}llcc@{}", "Features & Model & AUROC & TPR at nominal 1\\% FPR", rows)
LU = rd("L_formal_NF-UNSW-NB15-v3_*_s*.csv")
LU = LU[(LU["代价上限"] == "≤1×") & (LU["设定"] == "LOOSE")]
gu = LU.groupby(["变体", "模型", "工作点"])["分数型成功率"].mean()
rows = [f"{'with TTL' if v == 'RAW' else 'no TTL'} & {m} & " + " & ".join(f"{gu.loc[(v, m, o)]:.3f}" for o in OPS) + "\\\\"
        for v in ["RAW", "noTTL"] for m in MODELS]
blocks["nottl_atk"] = box("UNSW, Score-Based Attacker, $\\bar{c}\\le1$, \\textsc{Loose}: With vs.\\ Without TTL (Mean over Ten Seeds)",
                          "tab:s-nottl-atk", "@{}llcccc@{}", "Features & Model & " + " & ".join(OPL), rows, "3pt")

# S17 强攻击复核
Y = rd("Y_strong_*_s*.csv")
O = rd("L_formal_*_s*.csv")
O = O[O["代价上限"] == "≤1×"]
m = Y.merge(O, on=["源", "变体", "种子", "模型", "设定", "工作点"], suffixes=("", "_o"))
m.to_csv(RES / "Y_strong_vs_orig.csv", index=False, encoding="utf-8-sig")
rows, prev = [], None
for (src, var, st, mod), gg in m.groupby(["源", "变体", "设定", "模型"], sort=False):
    pass
order = [(s, v, st, md) for s, v in [("NF-UNSW-NB15-v3", "RAW"), ("NF-UNSW-NB15-v3", "noTTL"), ("NF-CSE-CIC-IDS2018-v3", "RAW")]
         for st in ["STRICT", "LOOSE"] for md in MODELS]
for s, v, st, md in order:
    gg = m[(m["源"] == s) & (m["变体"] == v) & (m["设定"] == st) & (m["模型"] == md)]
    if gg.empty:
        continue
    key = (s, v)
    if prev is not None and key != prev:
        rows.append("\\midrule")
    prev = key
    cells = []
    for o in ["FPR 0.1%", "FPR 1.0%"]:
        x = gg[gg["工作点"] == o]
        cells.append(f"{x['分数型成功率'].mean():.3f} & {x['强攻击成功率'].mean():.3f}")
    x1 = gg[gg["工作点"] == "FPR 1.0%"]
    g2 = gg[gg["工作点"].isin(["FPR 0.1%", "FPR 1.0%"])]
    dmax = (g2["强攻击成功率"] - g2["分数型成功率"]).max()
    lab = DS[s] + ("" if v == "RAW" else " no TTL")
    rows.append(f"{lab} & {md} & {ST[st]} & " + " & ".join(cells) + f" & {dmax:+.3f} & {int(x1['每流平均查询'].mean()):,}\\\\".replace(",", "{,}"))
blocks["strong"] = box("Original Score-Based Attacker vs.\\ Strong Attacker on the Same Flows ($\\bar{c}\\le1$, Mean over Ten Seeds). "
                       "Max.\\ Gain Is the Largest Per-Seed Increase over Both Operating Points.",
                       "tab:s-strong", "@{}lllccccrr@{}",
                       "Data & Model & Setting & \\multicolumn{2}{c}{FPR 0.1\\%: orig.\\ / strong} & \\multicolumn{2}{c}{FPR 1\\%: orig.\\ / strong} & Max.\\ gain & Queries/flow",
                       rows, "3pt")
print("strong-attack zero-violation check:", m["构造流违反率"].max())

# S18 实际 FPR
X = pd.read_csv(RES / "X_realized_fpr.csv")
rows, first = [], True
for ds, dl in DS.items():
    for var in ["RAW", "noTTL"]:
        xx = X[(X["源"] == ds) & (X["变体"] == var)]
        if xx.empty:
            continue
        if not first:
            rows.append("\\midrule")
        first = False
        for md in MODELS:
            cells = []
            for op in ["0.1%", "1.0%", "5.0%"]:
                r = xx[(xx["模型"] == md) & (xx["op"] == op)].iloc[0]
                z = f"$^{{*}}$" if r["thr_zero"] > 0 else ""
                cells.append(f"{100*r['fpr_mean']:.2f} ({100*r['fpr_min']:.2f}--{100*r['fpr_max']:.2f}){z}")
            rows.append(f"{dl}{'' if var == 'RAW' else ' no TTL'} & {md} & " + " & ".join(cells) + "\\\\")
blocks["fpr"] = box("False-Positive Rate (\\%) Attained on the Test Split by Each Nominal Threshold: Mean (Min--Max) over Ten Seeds. "
                    "$^{*}$Threshold Equals Zero in Every Seed because of Tied Benign Scores.",
                    "tab:s-fpr", "@{}llccc@{}", "Data & Model & Nominal 0.1\\% & Nominal 1\\% & Nominal 5\\%", rows, "3pt")

OUT.mkdir(parents=True, exist_ok=True)
for k, v in blocks.items():
    (OUT / f"{k}.tex").write_text(v, encoding="utf-8")
print("written:", ", ".join(blocks))
