"""
24_aggregate_icl.py
汇总新稿 A 的 GPU 结果：
  第一批（22 脚本，S_tabpfn_icl_*.csv）：TabPFN 未加固 vs 加固（追加式加固），RF 对照；
  第二批（23 脚本，T_aicl_*.csv + T_aicl_flows_*.csv）：本文随机可实现扰动加固 vs AICL 基线，同一批攻击流配对比较。
输出（03_结果）：
  U_icl_batch1_summary.csv   第一批：各模型 × 设定 × 工作点 × 代价上限 的分数型绕过率（种子均值 ± 标准差）
  U_aicl_summary.csv         第二批：同上，并附检测指标与两种加固的成本
  U_aicl_paired_tests.csv    第二批：关键模型对的配对 McNemar 精确检验（合并全部种子的逐流结果），1% 误报率
用法（项目根目录）：python 04_代码/24_aggregate_icl.py
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "03_结果"
CAPS = {"≤0.1×": 0.1, "≤1×": 1.0, "≤10×": 10.0}
PAIRS = [("TabPFN-hard", "TabPFN"), ("TabPFN-aicl", "TabPFN"), ("TabPFN-hard", "TabPFN-aicl"),
         ("RF-hard", "RF-ctx"), ("RF-aicl", "RF-ctx"), ("TabPFN-hard", "RF-hard"),
         ("TabPFN-hard", "TabPFN-noise"), ("RF-hard", "RF-noise")]


def load(pattern, exclude=("smoke",)):
    fs = [f for f in sorted(glob.glob(str(RES / pattern))) if not any(e in f for e in exclude)]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else None


def summarize(d, keys):
    g = d.groupby(keys, sort=False)
    return g.agg(种子数=("种子", "nunique"), 绕过率均值=("分数型成功率", "mean"), 绕过率标准差=("分数型成功率", "std"),
                 AUROC均值=("AUROC", "mean"), TPR1均值=("TPR@FPR1%", "mean"), 违反率最大=("构造流违反率", "max")).reset_index()


def mcnemar(a, b):
    """a、b 为同一批流上的成功(1)/失败(0)；返回 (只 a 成功数, 只 b 成功数, 精确 p 值)。"""
    n01 = int(((a == 1) & (b == 0)).sum())
    n10 = int(((a == 0) & (b == 1)).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, p


def main():
    b1 = load("S_tabpfn_icl_*.csv")
    if b1 is not None:
        keys = ["源", "variant", "模型", "设定", "工作点", "代价上限"]
        s1 = summarize(b1.rename(columns={"AUROC": "AUROC"}), keys)
        s1.to_csv(RES / "U_icl_batch1_summary.csv", index=False, encoding="utf-8-sig")
        v = s1[s1["工作点"] == "FPR 1.0%"].pivot_table(index=["源", "variant", "模型"], columns="代价上限", values="绕过率均值", sort=False)
        print("第一批（1% 误报率，STRICT，分数型绕过率，种子均值）：")
        print(v.round(3).to_string(), "\n")

    b2 = load("T_aicl_*.csv", exclude=("smoke", "flows", "transfer"))
    if b2 is None:
        print("尚无第二批结果（T_aicl_*.csv）")
        return
    keys = ["源", "攻击强度", "模型", "设定", "工作点", "代价上限"]
    s2 = summarize(b2, keys)
    cost = b2.groupby(["源", "种子", "攻击强度"]).agg(hard耗时s=("hard耗时s", "first"), aicl耗时s=("aicl耗时s", "first"),
                                                 aicl查询数=("aicl查询数", "first")).reset_index()
    s2.to_csv(RES / "U_aicl_summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    v = s2[s2["工作点"] == "FPR 1.0%"].pivot_table(index=["源", "攻击强度", "设定", "模型"], columns="代价上限", values="绕过率均值", sort=False)
    print("第二批（1% 误报率，分数型绕过率，种子均值）：")
    print(v.round(3).to_string())
    print("\n检测指标（种子均值）：")
    print(s2.drop_duplicates(["源", "攻击强度", "模型"])[["源", "攻击强度", "模型", "AUROC均值", "TPR1均值"]].round(4).to_string(index=False))
    print("\n加固成本：")
    print(cost.round(1).to_string(index=False))
    print(f"\n构造流最大违反率：{b2['构造流违反率'].max()}（必须为 0）")

    tr = load("T_aicl_transfer_*.csv")
    if tr is not None:
        tv = tr.groupby(["源", "替代模型", "构造代价上限", "目标模型", "工作点"], sort=False)["迁移成功率"].agg(["mean", "std", "count"]).reset_index()
        tv.to_csv(RES / "U_aicl_transfer_summary.csv", index=False, encoding="utf-8-sig")
        print("\n迁移攻击成功率（种子均值，1% 误报率）：")
        print(tv[tv["工作点"] == "FPR 1.0%"].pivot_table(index=["源", "替代模型", "构造代价上限"], columns="目标模型",
                                                        values="mean", sort=False).round(3).to_string())
    fs = [f for f in sorted(glob.glob(str(RES / "T_aicl_flows_*.csv"))) if "smoke" not in f]
    if not fs:
        print("尚无逐流结果（T_aicl_flows_*.csv），跳过配对检验")
        return
    fl = pd.concat([pd.read_csv(f).assign(攻击强度=("strong" if "_strong" in f else "normal") + ("_ep" if "_ep" in f else ""))
                    for f in fs], ignore_index=True)
    rows = []
    for (src, strength, setting, op), g in fl[fl["工作点"].isin(["FPR 1.0%", "FPR 5.0%"])].groupby(["源", "攻击强度", "设定", "工作点"]):
        w = g.pivot_table(index=["种子", "流"], columns="模型", values="最小成功代价", aggfunc="first")
        for cap_name, cap in CAPS.items():
            succ = (w <= cap + 1e-12).astype(int)
            for a, b in PAIRS:
                if a not in succ or b not in succ:
                    continue
                n01, n10, p = mcnemar(succ[a].to_numpy(), succ[b].to_numpy())
                rows.append({"源": src, "攻击强度": strength, "设定": setting, "工作点": op, "代价上限": cap_name, "模型A": a, "模型B": b, "流数": len(succ),
                             "A绕过率": succ[a].mean(), "B绕过率": succ[b].mean(), "只A被绕过": n01, "只B被绕过": n10,
                             "McNemar精确p": p})
    t = pd.DataFrame(rows)
    t.to_csv(RES / "U_aicl_paired_tests.csv", index=False, encoding="utf-8-sig")
    print("\n配对 McNemar 精确检验（1% 与 5% 误报率，合并种子的逐流结果）：")
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
