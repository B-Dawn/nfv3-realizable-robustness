"""
22_tabpfn_icl_defense.py
新稿 A 验证：免训练的"上下文加固"防御——把满足网络约束的扰动攻击流加入 TabPFN 上下文，检验绕过率是否下降。

用法（项目根目录）：
  python 04_代码/22_tabpfn_icl_defense.py --variant base   # TabPFN 原上下文（1000 条）
  python 04_代码/22_tabpfn_icl_defense.py --variant hard   # TabPFN 加固上下文（原上下文中随机换掉 aug 条为加固样本，总数仍 1000）
  公共参数：[--src NF-ToN-IoT-v3] [--seed 0] [--ctx 1000] [--aug 200] [--n 10] [--neval 1000] [--device cpu]
输出：03_结果/S_tabpfn_icl_<源>_s<种子>_<variant>.csv

设计要点：
- 加固样本只来自训练集中未进上下文的攻击流，施加 STRICT 动作空间内的随机可实现动作（不查询任何模型，与测试集无交集），
  逐条用 check() 复核约束，违反率必须为 0。
- 对照：随机森林只用同一批上下文（RF-ctx）与同一份加固上下文（RF-ctx-aug，相当于对抗增广重训）；随机森林很快，两个 variant 都跑。
- 攻击直接查询被测模型本身（加固后的模型），即攻击者知道并针对防御，属于自适应评估。
- 阈值一律取该模型在验证集良性流上的分位数（固定误报率比较）；选流沿用 20 脚本：在 1%/5%/0.5 三个工作点均被检出。
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from nfv3_constraints import apply_split, check  # noqa: E402

_spec = importlib.util.spec_from_file_location("pilot", HERE / "20_tabpfn_pilot.py")
pl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pl)
ad = pl.ad


def augment(pool, k, allf, seed):
    """从攻击流池中分层抽 k 条，施加 STRICT 随机可实现动作（代价上限从 0.1–10× 中均匀选），返回加固样本（标签 1）。"""
    rng = np.random.default_rng(seed + 100)
    src = pl.strat_sample(pool, k, seed + 100)[allf].reset_index(drop=True)
    caps = rng.choice(ad.LEVELS, size=len(src))
    act = ad.sample_actions(src, rng, "STRICT", caps)
    Y = ad.build(src, act, "STRICT")
    v = check(Y)
    bad = int(np.any(list(v.values()), axis=0).sum())
    print(f"加固样本 {len(Y)} 条，约束违反 {bad} 条（必须为 0）", flush=True)
    if bad:
        raise SystemExit("加固样本违反约束，停止")
    return Y[allf].reset_index(drop=True)


def evaluate(name, model, feats, V, T, te_att, n, seed, rows, meta):
    t1 = time.time()
    sv = model.predict_proba(V[feats])[:, 1]
    st = model.predict_proba(T[feats])[:, 1]
    ben = sv[V.Label.to_numpy() == 0]
    thrs = {f"FPR {f:.1%}": float(np.quantile(ben, 1 - f)) for f in ad.FPRS}
    thrs["默认 0.5"] = 0.5
    auc = roc_auc_score(T.Label, st)
    tpr1 = float((st[T.Label.to_numpy() == 1] > thrs["FPR 1.0%"]).mean())
    print(f"\n[{name}] AUROC {auc:.4f}，1% 误报率下检出率 {tpr1:.3f}（推理 {time.time() - t1:.0f}s）", flush=True)
    rng = np.random.default_rng(seed)
    s_att = model.predict_proba(te_att[feats])[:, 1]
    sel_thr = max(thrs["FPR 1.0%"], thrs["FPR 5.0%"], thrs["默认 0.5"])
    det = te_att[s_att > sel_thr]
    if not len(det):
        print("  STRICT：无可攻击流，跳过", flush=True)
        return
    X0 = det.iloc[rng.choice(len(det), size=min(n, len(det)), replace=False)]
    t1 = time.time()
    hard, sb, viol = ad.run(model, feats, thrs, X0, "STRICT", rng)
    for t, thr in thrs.items():
        for cap in ad.CAPS_REPORT:
            rows.append({**meta, "模型": name, "AUROC": auc, "TPR@FPR1%": tpr1, "设定": "STRICT", "工作点": t, "阈值": thr,
                         "代价上限": f"≤{cap:g}×", "攻击流数": len(X0), "判决型成功率": hard[t][cap],
                         "分数型成功率": sb[t][cap], "构造流违反率": viol})
    f1 = sb["FPR 1.0%"]
    print(f"  STRICT n={len(X0)}，FPR1% 分数型 ≤0.1× {f1[0.1]:.0%} / ≤1× {f1[1.0]:.0%} / ≤10× {f1[10.0]:.0%}，"
          f"违反率 {viol:.4%}（{time.time() - t1:.0f}s）", flush=True)


def main(src, seed, ctx, aug, n, neval, variant, device):
    t0 = time.time()
    d = apply_split(pd.read_pickle(ad.PROC / f"{src}.pkl"), "random", seed=seed)
    allf = [c for c in d.columns if c not in ad.NON_FEAT]
    tr, va, te = d[d.split == "train"], d[d.split == "val"], d[d.split == "test"]
    C = pl.strat_sample(tr, ctx, seed)
    V = pl.strat_sample(va, neval, seed + 1)
    T = pl.strat_sample(te, neval, seed + 2)
    te_att = T[T.Label == 1][allf]
    pool = tr[(tr.Label == 1) & (~tr.index.isin(C.index))]
    A = augment(pool, aug, allf, seed)
    Xc, yc = C[allf].reset_index(drop=True), C.Label.to_numpy()
    # 加固上下文保持总条数不变（TabPFN 在 CPU 上限 1000 条，也让对比只差"内容"不差"数量"）：
    # 从原上下文随机去掉 len(A) 条，再放入加固样本。
    keep = np.sort(np.random.default_rng(seed + 200).choice(len(Xc), size=len(Xc) - len(A), replace=False))
    Xh = pd.concat([Xc.iloc[keep], A], ignore_index=True)
    yh = np.concatenate([yc[keep], np.ones(len(A), dtype=yc.dtype)])
    print(f"{src} s{seed}：上下文 {len(Xc)}，加固后 {len(Xh)}，验证/测试各 {neval}，variant={variant}", flush=True)
    rows, meta = [], {"源": src, "种子": seed, "variant": variant, "加固条数": aug}

    # 随机森林对照（很快，两个 variant 都跑，方便核对一致性）
    rf = RandomForestClassifier(n_estimators=100, max_depth=20, n_jobs=-1, random_state=seed)
    evaluate("RF-ctx", rf.fit(Xc, yc), allf, V, T, te_att, n, seed, rows, meta)
    rf2 = RandomForestClassifier(n_estimators=100, max_depth=20, n_jobs=-1, random_state=seed)
    evaluate("RF-ctx-aug（增广重训）", rf2.fit(Xh, yh), allf, V, T, te_att, n, seed, rows, meta)

    tab, _ = pl.load_tabpfn(seed, "fit_with_cache", device)
    Xfit, yfit = (Xc, yc) if variant == "base" else (Xh, yh)
    t1 = time.time()
    tab.fit(Xfit.to_numpy(np.float32), yfit)
    print(f"TabPFN fit {time.time() - t1:.1f}s（上下文 {len(Xfit)} 条）", flush=True)

    class TabWrap:
        def __init__(self, m, bs=2000):
            self.m, self.bs = m, bs

        def predict_proba(self, X):
            A_ = np.asarray(X, dtype=np.float32)
            return np.vstack([self.m.predict_proba(A_[i:i + self.bs]) for i in range(0, len(A_), self.bs)])

    name = "TabPFN-2" if variant == "base" else "TabPFN-2 上下文加固"
    evaluate(name, TabWrap(tab), allf, V, T, te_att, n, seed, rows, meta)

    rep = pd.DataFrame(rows)
    out = ad.RES / (f"S_tabpfn_icl_{src}_s{seed}_{variant}.csv" if variant == "base" or aug == 200 else f"S_tabpfn_icl_{src}_s{seed}_{variant}_aug{aug}.csv")
    rep.to_csv(out, index=False, encoding="utf-8-sig")
    v = rep[rep["工作点"] == "FPR 1.0%"].pivot_table(index="模型", columns="代价上限", values="分数型成功率", sort=False)
    print("\n1% 误报率下分数型绕过率：")
    print(v.round(2).to_string())
    print(f"构造流最大违反率：{rep['构造流违反率'].max()}（必须为 0）")
    print(f"已写入 {out}，总用时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="NF-ToN-IoT-v3", choices=ad.DATASETS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=1000)
    ap.add_argument("--aug", type=int, default=200)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--neval", type=int, default=1000)
    ap.add_argument("--variant", choices=["base", "hard"], default="hard")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    main(a.src, a.seed, a.ctx, a.aug, a.n, a.neval, a.variant, a.device)
