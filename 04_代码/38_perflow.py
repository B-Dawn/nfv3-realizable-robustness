"""
38_perflow.py
逐流重跑主攻击（与 11 脚本正式模式完全相同的模型、阈值、样本抽取与随机数序列），额外保存每条流的结果与攻击类型，
用于：按攻击类型报告、bootstrap 置信区间。汇总后必须与 L_formal 逐项相同（脚本末尾自检）。
UNSW 运行时请设置 NFV3_BIDIR_TTL=1（与修正后的主结果一致）。
用法：python 04_代码/38_perflow.py <源> --seed s
输出：03_结果/F_perflow_<源>_s<seed>.csv（每行一条流 × 模型 × 设定 × 工作点：攻击类型、分数型最小成功代价）
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("ad", HERE / "11_adaptive_search.py")
ad = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ad)
from nfv3_constraints import apply_split  # noqa: E402

KEEP = {}


class T(ad.Tracker):
    def __init__(self, n, thrs):
        super().__init__(n, thrs)
        KEEP["trk"] = self


ad.Tracker = T


def main(src, seed, n=200, variant="RAW"):
    d = apply_split(pd.read_pickle(ad.PROC / f"{src}.pkl"), "random", seed=seed)
    allf = [c for c in d.columns if c not in ad.NON_FEAT]
    te_full = d[(d.split == "test") & (d.Label == 1)]
    te = te_full[allf]
    va = d[d.split == "val"]
    rows, check = [], []
    for mname in ("MLP", "RF", "XGB"):
        b = joblib.load(ad.MOD / f"{src}_{variant}_{mname}_s{seed}.joblib")
        model, feats = b["model"], b["features"]
        ben = model.predict_proba(va[feats])[:, 1][va.Label.to_numpy() == 0]
        thrs = {f"FPR {f:.1%}": float(np.quantile(ben, 1 - f)) for f in ad.FPRS}
        thrs["默认 0.5"] = 0.5
        for setting in ("STRICT", "LOOSE"):
            rng = np.random.default_rng(seed)
            s_te = model.predict_proba(te[feats])[:, 1]
            det = te[s_te > max(thrs.values())]
            X0 = det.iloc[rng.choice(len(det), size=min(n, len(det)), replace=False)]
            atk = te_full.loc[X0.index, "Attack"].astype(str).to_numpy()
            hard, sb, viol = ad.run(model, feats, thrs, X0, setting, rng)
            trk = KEEP["trk"]
            for t in thrs:
                best = trk.best[t]
                check.append((mname, setting, t, float((best <= 1 + 1e-12).mean()), sb[t][1.0]))
                for i in range(len(X0)):
                    rows.append({"源": src, "变体": variant, "种子": seed, "模型": mname, "设定": setting, "工作点": t,
                                 "攻击类型": atk[i], "最小成功代价": best[i]})
    for m, st, t, a, b in check:
        assert abs(a - b) < 1e-12, (m, st, t, a, b)
    pd.DataFrame(rows).to_csv(ad.RES / (f"F_perflow_{src}_s{seed}.csv" if variant == "RAW" else f"F_perflow_{src}_{variant}_s{seed}.csv"), index=False, encoding="utf-8-sig")
    print(f"{src} s{seed}: 自检通过（逐流汇总 = 分数型成功率），{len(rows)} 行", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variant", default="RAW")
    a = ap.parse_args()
    main(a.src, a.seed, variant=a.variant)
