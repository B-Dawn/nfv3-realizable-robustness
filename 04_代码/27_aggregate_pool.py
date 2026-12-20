"""
27_aggregate_pool.py
增量实验（重训多样性）第 3 步：汇总 26 脚本结果，按事先写定的判定规则给出结论。

主指标：分数型攻击成功率（逃逸率），代价上限 ≤1×，工作点 FPR 0.1% 与 1%，STRICT 与 LOOSE 分开。
输出（03_结果/）：
  T_pool_spread.csv     固定切分下 K 个重训模型在评估半区上的逃逸率分布（极差、中位数、是否"翻转"）
  T_pool_selection.csv  按选择半区挑模型：挑中 / 随机期望 / 事后最优，收益与后悔值
  T_pool_ensemble.csv   合成模型（ENS3/5/10）与单模型中位数对比，附检测 TPR 变化
  T_pool_variance.csv   方差分解：切分间 / 重训间 / 攻击随机性
  T_pool_report.md      判定规则逐条结论
用法（项目根目录）：python 04_代码/27_aggregate_pool.py [--quick]
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "03_结果"
OPS = ["FPR 0.1%", "FPR 1.0%"]
CAP = "≤1×"
KEY = ["源", "变体", "仅初始化", "模型", "设定", "工作点"]


def load(prefix, quick):
    fs = [f for f in sorted(RES.glob(f"{prefix}_*.csv")) if quick == f.stem.endswith("_quick")]
    if not fs:
        raise SystemExit(f"没有找到 {prefix}_*.csv")
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def main(quick):
    a = load("T_pool_attack", quick)
    det = load("T_pool_detect", quick)
    a = a[(a["代价上限"] == CAP) & (a["工作点"].isin(OPS))]
    a = a.rename(columns={"分数型成功率": "逃逸率"})
    a["重训"] = a["目标"].str.extract(r"^r(\d+)$")[0].astype(float)
    mem = a[a["重训"].notna() & (a["攻击种子"] == 0)]
    ens = a[a["目标"].str.startswith("ENS") & (a["攻击种子"] == 0)]
    S = KEY + ["切分"]

    # 1. 固定切分下的离散程度
    ev = mem[mem["半区"] == "eval"]
    spread = ev.groupby(S)["逃逸率"].agg(K="count", 最小="min", 中位数="median", 最大="max").reset_index()
    spread["极差"] = spread["最大"] - spread["最小"]
    spread["重训即翻转(极差≥0.3)"] = spread["极差"] >= 0.3
    spread.to_csv(RES / "T_pool_spread.csv", index=False, encoding="utf-8-sig")

    # 2. 按选择半区挑模型
    piv = mem.pivot_table(index=S + ["目标"], columns="半区", values="逃逸率").reset_index()
    sel_rows = []
    for k, g in piv.groupby(S):
        mn = g["sel"].min()
        picked = g.loc[g["sel"] == mn, "eval"].mean()  # 并列时取并列者的平均（等价于随机打破平局）
        rnd, orc = g["eval"].mean(), g["eval"].min()
        sel_rows.append(dict(zip(S, k), 挑中=picked, 随机期望=rnd, 事后最优=orc, 收益=rnd - picked,
                             后悔值=picked - orc, 选择半区与评估半区相关=g[["sel", "eval"]].corr().iloc[0, 1]
                             if g["sel"].std() > 0 and g["eval"].std() > 0 else np.nan))
    sel = pd.DataFrame(sel_rows)
    sel.to_csv(RES / "T_pool_selection.csv", index=False, encoding="utf-8-sig")

    # 3. 合成模型
    med = ev.groupby(S)["逃逸率"].median().rename("单模型中位数")
    ee = ens[ens["半区"] == "eval"].pivot_table(index=S, columns="目标", values="逃逸率")
    ensd = ee.join(med).reset_index()
    tprc = "TPR|FPR 1.0%"
    dm = det[det["目标"].str.match(r"^r\d+$")].groupby(["源", "变体", "仅初始化", "切分", "模型"])[tprc].median()
    de = det[det["目标"].str.startswith("ENS")].pivot_table(index=["源", "变体", "仅初始化", "切分", "模型"],
                                                          columns="目标", values=tprc)
    dd = de.sub(dm, axis=0).add_prefix("TPR变化@1%_").reset_index()
    ensd = ensd.merge(dd, on=["源", "变体", "仅初始化", "切分", "模型"], how="left")
    ensd.to_csv(RES / "T_pool_ensemble.csv", index=False, encoding="utf-8-sig")

    # 4. 方差分解（每个 KEY 组合跨切分）
    var_rows = []
    for k, g in ev.groupby(KEY):
        by = g.groupby("切分")["逃逸率"]
        between = by.mean().var(ddof=1) if by.ngroups > 1 else np.nan
        within = by.var(ddof=1).mean()
        an = a[(a["目标"] == "r0") & (a["半区"] == "eval")]
        an = an[np.logical_and.reduce([an[c] == v for c, v in zip(KEY, k)])]
        attack = an.groupby("切分")["逃逸率"].var(ddof=1).mean() if len(an) else np.nan
        var_rows.append(dict(zip(KEY, k), 切分数=by.ngroups, 切分间方差=between, 重训间方差=within,
                             攻击随机方差=attack))
    var = pd.DataFrame(var_rows)
    var.to_csv(RES / "T_pool_variance.csv", index=False, encoding="utf-8-sig")

    # 5. 判定规则（事先写定）
    lines = ["# 重训多样性增量：判定结果", "", f"主指标：分数型逃逸率，代价上限 {CAP}；工作点 {', '.join(OPS)}。", ""]
    lines.append("判定只用主设计（重抽训练样本 + 换初始化）；“仅初始化”对照组只用于方差来源分析。")
    lines.append("")
    main_sel, main_ens, main_sp = sel[~sel["仅初始化"]], ensd[~ensd["仅初始化"]], spread[~spread["仅初始化"]]
    for setting in ("STRICT", "LOOSE"):
        for op in OPS:
            s = main_sel[(main_sel["设定"] == setting) & (main_sel["工作点"] == op)]
            g = s.groupby(["源", "变体", "模型"])["收益"].mean()
            ok = (g >= 0.05).mean() if len(g) else np.nan
            room = s[s["随机期望"] >= 0.05].groupby(["源", "变体", "模型"])["收益"].mean()
            ok_room = (room >= 0.05).mean() if len(room) else np.nan
            e = main_ens[(main_ens["设定"] == setting) & (main_ens["工作点"] == op)]
            ens_cols = sorted([c for c in e.columns if re.fullmatch(r"ENS\d+", c)], key=lambda c: int(c[3:]))
            big = ens_cols[-1] if ens_cols else None
            if big:
                tpr = e.get(f"TPR变化@1%_{big}", pd.Series(0.0, index=e.index)).fillna(0)
                better = ((e[big] < e["单模型中位数"]) & (tpr >= -0.01)).mean()
            else:
                better = np.nan
            sp = main_sp[(main_sp["设定"] == setting) & (main_sp["工作点"] == op)]
            lines += [f"## {setting} · {op}",
                      f"- 按验证鲁棒性挑模型：收益≥0.05 的（数据集×变体×模型）组合占比 {ok:.2f}"
                      f"（≥2/3 判为有效，否则判为不可迁移）→ **{'有效' if ok >= 2 / 3 - 1e-9 else '不可迁移'}**；"
                      f"仅看有改进空间（随机期望≥0.05）的组合：{ok_room:.2f}（{len(room)} 个组合）",
                      f"- 合成模型 {big} 优于单模型中位数且 TPR 降幅≤0.01 的组合占比 {better:.2f}",
                      f"- 固定切分下重训极差≥0.3 的组合占比 {sp['重训即翻转(极差≥0.3)'].mean():.2f}"
                      f"（最大极差 {sp['极差'].max():.3f}）", ""]
    (RES / "T_pool_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("已写入 T_pool_spread / selection / ensemble / variance / report")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
