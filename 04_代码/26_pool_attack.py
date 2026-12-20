"""
26_pool_attack.py
增量实验（重训多样性）第 2 步：在固定攻击流池上攻击模型池中的每个模型，以及若干"平均分数"合成模型。

设计要点：
  - 攻击流池：测试集攻击流按固定种子分成"选择用(sel)"与"评估用(eval)"两半；每半先随机取候选（最多 CAND 条），
    再取"被池内所有单模型和所有合成模型在各自最严工作点下都检出"的流，抽 n 条。所有模型攻击同一批流（配对比较）。
  - 攻击器复用 11_adaptive_search.run（同样的动作空间、查询预算、约束复核）。合成模型被直接攻击（自适应攻击者）。
  - 合成模型 ENS<m> = 池内前 m 个重训模型的预测概率平均；阈值在同一验证集良性流上重新标定。
  - 攻击随机性：每个目标用攻击种子 A=0；重训 r0 与 ENS<k> 额外用 --attack-reps 个种子重复，用于估计攻击噪声。

用法（项目根目录）：
  python 04_代码/26_pool_attack.py <源> --split-seed 0 --k 10 [--variant RAW|noTTL] [--init-only] [--n 200]
         [--ens 3,5,10] [--attack-reps 3] [--quick]
输出：03_结果/T_pool_attack_<...>.csv（攻击）、T_pool_detect_<...>.csv（同一测试集检测性能）、T_pool_base_<...>.csv（候选流检出率）
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from nfv3_constraints import apply_split  # noqa: E402


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


a11 = _load("a11", "11_adaptive_search.py")
p25 = _load("p25", "25_retrain_pool.py")

ROOT = HERE.parent
PROC, RES, MOD = ROOT / "01_数据" / "processed", ROOT / "03_结果", ROOT / "05_模型" / "pool"
NON_FEAT = {"Label", "Attack", "split", "FLOW_START_MILLISECONDS"}
FPRS = [0.001, 0.01, 0.05]
CAND = 20_000
MODELS = ("MLP", "RF", "XGB")


class MeanEnsemble:
    """若干已训练模型的预测概率平均（供攻击器调用 predict_proba）。"""

    def __init__(self, members):
        self.members = members

    def predict_proba(self, X):
        p = np.mean([m.predict_proba(X)[:, 1] for m in self.members], axis=0)
        return np.column_stack([1 - p, p])


def thresholds(model, va, feats):
    ben = model.predict_proba(va[feats])[:, 1][va.Label.to_numpy() == 0]
    t = {f"FPR {f:.1%}": float(np.quantile(ben, 1 - f)) for f in FPRS}
    t["默认 0.5"] = 0.5
    return t


def main(src, split, k, variant, init_only, n, ens_sizes, reps, quick):
    t0 = time.time()
    if quick:
        a11.Q_RAND, a11.ROUNDS, a11.LAM = 50, 3, 5
    T = p25.tag(src, variant, init_only, split, quick)
    d = apply_split(pd.read_pickle(PROC / f"{src}.pkl"), "random", seed=split)
    allf = [c for c in d.columns if c not in NON_FEAT]
    va = d[d.split == "val"]
    att = d[(d.split == "test") & (d.Label == 1)][allf]
    rng0 = np.random.default_rng(10_000 + split)
    perm = rng0.permutation(len(att))
    halves = {"sel": att.iloc[perm[: len(perm) // 2]], "eval": att.iloc[perm[len(perm) // 2:]]}
    halves = {h: x.iloc[rng0.choice(len(x), size=min(CAND, len(x)), replace=False)] for h, x in halves.items()}

    te = p25.b04.cap(d[d.split == "test"], 20_000 if quick else p25.b04.N_TEST, split)
    yt = te.Label.to_numpy()
    rows, base_rows, det_rows = [], [], []
    for mname in MODELS:
        targets = {}
        bundles = [joblib.load(MOD / f"{T}_{mname}_r{r}.joblib") for r in range(k)]
        feats = bundles[0]["features"]
        for r, b in enumerate(bundles):
            targets[f"r{r}"] = (b["model"], b["thresholds"])
        for m in ens_sizes:
            if m <= k:
                e = MeanEnsemble([b["model"] for b in bundles[:m]])
                targets[f"ENS{m}"] = (e, thresholds(e, va, feats))
        for name, (model, thrs) in targets.items():
            st = model.predict_proba(te[feats])[:, 1]
            row = {"源": src, "变体": variant, "仅初始化": init_only, "切分": split, "模型": mname, "目标": name,
                   "AUROC": roc_auc_score(yt, st)}
            for t, thr in thrs.items():
                row[f"TPR|{t}"] = float((st[yt == 1] > thr).mean())
                row[f"FPR|{t}"] = float((st[yt == 0] > thr).mean())
            det_rows.append(row)
        # 被所有目标在其最严工作点下检出的攻击流
        pools = {}
        for h, X in halves.items():
            det = np.ones(len(X), bool)
            for name, (model, thrs) in targets.items():
                hit = model.predict_proba(X[feats])[:, 1] > max(thrs.values())
                base_rows.append({"源": src, "变体": variant, "仅初始化": init_only, "切分": split, "模型": mname,
                                  "目标": name, "半区": h, "候选数": len(X), "最严工作点检出率": float(hit.mean())})
                det &= hit
            pool = X[det]
            pools[h] = pool.iloc[np.random.default_rng(split).choice(len(pool), size=min(n, len(pool)),
                                                                      replace=False)] if len(pool) else pool
            print(f"  {T} {mname} {h}: 候选 {len(X)}，全体检出 {det.sum()}，取 {len(pools[h])}", flush=True)
        for name, (model, thrs) in targets.items():
            seeds = range(reps) if name in ("r0", f"ENS{max(ens_sizes)}") else range(1)
            for A in seeds:
                for h, X0 in pools.items():
                    if not len(X0):
                        continue
                    for setting in ("STRICT", "LOOSE"):
                        t1 = time.time()
                        hard, sb, viol = a11.run(model, feats, thrs, X0, setting, np.random.default_rng(1000 * A + split))
                        for t, thr in thrs.items():
                            for cap in a11.CAPS_REPORT:
                                rows.append({"源": src, "变体": variant, "仅初始化": init_only, "切分": split,
                                             "模型": mname, "目标": name, "攻击种子": A, "半区": h, "设定": setting,
                                             "工作点": t, "阈值": thr, "代价上限": f"≤{cap:g}×", "样本数": len(X0),
                                             "判决型成功率": hard[t][cap], "分数型成功率": sb[t][cap],
                                             "构造流违反率": viol})
                        print(f"    {mname} {name} A{A} {h} {setting}: FPR1% ≤1× 分数型 {sb['FPR 1.0%'][1.0]:.3f}"
                              f"，违反率 {viol:.4%}（{time.time() - t1:.0f}s）", flush=True)
    rep = pd.DataFrame(rows)
    out = RES / f"T_pool_attack_{T}.csv"
    rep.to_csv(out, index=False, encoding="utf-8-sig")
    pd.DataFrame(base_rows).to_csv(RES / f"T_pool_base_{T}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(det_rows).to_csv(RES / f"T_pool_detect_{T}.csv", index=False, encoding="utf-8-sig")
    if len(rep):
        print(f"构造流最大违反率：{rep['构造流违反率'].max()}（必须为 0）")
    print(f"已写入 {out}，用时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", choices=p25.DATASETS)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--variant", default="RAW", choices=["RAW", "noTTL"])
    ap.add_argument("--init-only", action="store_true")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--ens", default="3,5,10")
    ap.add_argument("--attack-reps", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    main(a.src, a.split_seed, a.k, a.variant, a.init_only, a.n,
         [int(x) for x in a.ens.split(",")], a.attack_reps, a.quick)
