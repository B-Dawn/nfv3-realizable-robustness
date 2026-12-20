"""
31_rq4_controls.py
RQ4 的两组对照（回应独立审稿 M6、M7）。复用 26 脚本完全相同的攻击流池（选择半 / 评估半，各 200 条，
被全部 10 个重训与 ENS 在最严工作点检出），只在评估半上做：

 (1) 容量匹配对照 CAP：用与 r0 相同的训练样本（抽样种子 10000*split）训练一个"容量约等于 10 个模型平均"的单模型
       RF：1000 棵树（原 100）；XGB：3000 棵树、学习率 0.01（原 300 棵、0.1）；MLP：隐藏层 (640, 320)（原 (64, 32)）。
     阈值在同一验证集良性流上标定；用与 26 脚本相同的自适应攻击（STRICT / LOOSE，攻击种子 0）攻击。
     若 ENS10 的优势主要来自容量，CAP 应与 ENS10 相近；若来自"不同训练样本的平均"，CAP 应接近单个重训。
 (2) 换攻击器评估：用 29 脚本的收紧动作空间（STRICT_R / LOOSE_R：现实 TTL、仅 PSH/URG、服务器 ACK、DoS 不放慢）
     攻击 r0..r9、ENS10、CAP，检验"在选择半上按原攻击器挑出的重训"在另一个攻击器下是否仍优于重训均值。

用法：python 04_代码/31_rq4_controls.py <源> --split-seed s [--variant RAW|noTTL]
输出：03_结果/U_ctrl_<tag>.csv（目标 × 攻击器 × 设定 × 工作点 × 代价上限），U_ctrl_detect_<tag>.csv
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
    s = importlib.util.spec_from_file_location(name, HERE / fname)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


p25 = _load("p25", "25_retrain_pool.py")
p26 = _load("p26", "26_pool_attack.py")
real = _load("real", "29_realistic_search.py")     # real.ad：被替换成收紧动作空间的 11 脚本实例
orig = _load("orig11", "11_adaptive_search.py")    # 未被替换的原攻击器
ROOT = HERE.parent
PROC, MOD, RES = ROOT / "01_数据" / "processed", ROOT / "05_模型" / "pool", ROOT / "03_结果"


def cap_model(mname):
    m = p25.b04.models()[mname]
    est = m.steps[-1][1] if hasattr(m, "steps") else m
    est.set_params(random_state=0)
    if mname == "RF":
        est.set_params(n_estimators=1000)
    elif mname == "XGB":
        est.set_params(n_estimators=3000, learning_rate=0.01)
    else:
        est.set_params(hidden_layer_sizes=(640, 320))
    return m


def main(src, split, variant, k=10, n=200):
    t0 = time.time()
    T = p25.tag(src, variant, False, split)
    d = apply_split(pd.read_pickle(PROC / f"{src}.pkl"), "random", seed=split)
    allf = [c for c in d.columns if c not in p26.NON_FEAT]
    va = d[d.split == "val"]
    att_all = d[(d.split == "test") & (d.Label == 1)]
    att = att_all[allf]
    rng0 = np.random.default_rng(10_000 + split)
    perm = rng0.permutation(len(att))
    halves = {"sel": att.iloc[perm[: len(perm) // 2]], "eval": att.iloc[perm[len(perm) // 2:]]}
    halves = {h: x.iloc[rng0.choice(len(x), size=min(p26.CAND, len(x)), replace=False)] for h, x in halves.items()}
    trall = d[d.split == "train"]
    tr0 = p25.b04.cap(trall, p25.b04.N_TRAIN, 10000 * split)
    te = p25.b04.cap(d[d.split == "test"], p25.b04.N_TEST, split)
    yt = te.Label.to_numpy()
    rows, drows = [], []
    for mname in p26.MODELS:
        bundles = [joblib.load(MOD / f"{T}_{mname}_r{r}.joblib") for r in range(k)]
        feats = bundles[0]["features"]
        targets = {f"r{r}": (b["model"], b["thresholds"]) for r, b in enumerate(bundles)}
        for m in (3, 5, 10):
            e = p26.MeanEnsemble([b["model"] for b in bundles[:m]])
            targets[f"ENS{m}"] = (e, p26.thresholds(e, va, feats))
        # 与 26 脚本相同的评估池（只依赖原目标集合）
        X = halves["eval"]
        det = np.ones(len(X), bool)
        for name, (model, thrs) in targets.items():
            det &= model.predict_proba(X[feats])[:, 1] > max(thrs.values())
        pool = X[det]
        X0 = pool.iloc[np.random.default_rng(split).choice(len(pool), size=min(n, len(pool)), replace=False)]
        # 容量匹配模型
        path = MOD / f"{T}_{mname}_CAP.joblib"
        t1 = time.time()
        if path.exists():
            cap = joblib.load(path)["model"]
        else:
            cap = cap_model(mname)
            cap.fit(tr0[feats], tr0.Label)
            joblib.dump({"model": cap, "features": feats}, path)
        cthr = p26.thresholds(cap, va, feats)
        sc = cap.predict_proba(te[feats])[:, 1]
        drow = {"源": src, "变体": variant, "切分": split, "模型": mname, "目标": "CAP", "AUROC": roc_auc_score(yt, sc),
                "训练秒": round(time.time() - t1, 1)}
        for t, thr in cthr.items():
            drow[f"TPR|{t}"] = float((sc[yt == 1] > thr).mean())
        drows.append(drow)
        print(f"  {T} {mname} CAP 训练/载入 {time.time() - t1:.0f}s，AUROC {drow['AUROC']:.4f}", flush=True)
        # (1) 原攻击器攻击 CAP
        for setting in ("STRICT", "LOOSE"):
            hard, sb, viol = orig.run(cap, feats, cthr, X0, setting, np.random.default_rng(split))
            for t in cthr:
                for c in orig.CAPS_REPORT:
                    rows.append({"源": src, "变体": variant, "切分": split, "模型": mname, "目标": "CAP", "攻击器": "原",
                                 "设定": setting, "工作点": t, "代价上限": f"≤{c:g}×", "分数型成功率": sb[t][c],
                                 "判决型成功率": hard[t][c], "违反率": viol})
        # (2) 收紧动作空间攻击器攻击全部目标
        X0r = X0.copy()
        X0r[real.DOS_COL] = real.is_dos(att_all.loc[X0.index, "Attack"])
        targets["CAP"] = (cap, cthr)
        for name, (model, thrs) in targets.items():
            if name in ("ENS3", "ENS5"):
                continue
            for setting in ("STRICT_R", "LOOSE_R"):
                hard, sb, viol = real.ad.run(model, feats, thrs, X0r, setting, np.random.default_rng(split))
                for t in thrs:
                    for c in real.ad.CAPS_REPORT:
                        rows.append({"源": src, "变体": variant, "切分": split, "模型": mname, "目标": name, "攻击器": "收紧",
                                     "设定": setting, "工作点": t, "代价上限": f"≤{c:g}×", "分数型成功率": sb[t][c],
                                     "判决型成功率": hard[t][c], "违反率": viol})
        print(f"  {T} {mname} 完成（累计 {time.time() - t0:.0f}s）", flush=True)
    out = RES / f"U_ctrl_{T}.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    pd.DataFrame(drows).to_csv(RES / f"U_ctrl_detect_{T}.csv", index=False, encoding="utf-8-sig")
    print(f"已写入 {out}，最大违反率 {pd.DataFrame(rows)['违反率'].max()}，用时 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--variant", default="RAW", choices=["RAW", "noTTL"])
    a = ap.parse_args()
    main(a.src, a.split_seed, a.variant)
