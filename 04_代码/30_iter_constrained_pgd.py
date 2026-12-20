"""
30_iter_constrained_pgd.py
迭代约束攻击基线（回应独立审稿 M3：一次性"先攻击后修复"是稻草人）。
仅 MLP（需要梯度）：在 log1p-标准化空间做符号梯度下降，**每一步**都用投影算子 P 映射回动作空间并从投影点继续，
记录每个样本迄今分数最低的可实现流（思路同 FENCE / CAPGD：优化过程中投影，而非事后一次投影）。
与 09 脚本 P_methods 使用同一模型、同一阈值（模型自带 threshold）、同一 200 个样本（同一随机数序列），可直接对照：
  (A) 一次性事后投影 PGD；(B) 动作空间随机搜索；(C) 本脚本的迭代投影 PGD。
代价：由投影得到的动作计算 max(追加包/原包, 追加时长/(原时长+1s))，分别报告 ≤1× 与 ≤10×（与 (B) 相同口径）。

用法：python 04_代码/30_iter_constrained_pgd.py <源> --seed s [--steps 100] [--n 200]
输出：03_结果/C_iterpgd_<源>_s<seed>.csv
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from nfv3_constraints import apply_split, check  # noqa: E402
from nfv3_projection import actions_from_adv, apply_actions  # noqa: E402

_s = importlib.util.spec_from_file_location("atk05", HERE / "05_unconstrained_attack.py")
atk05 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(atk05)

ROOT = HERE.parent
PROC, MOD, RES = ROOT / "01_数据" / "processed", ROOT / "05_模型", ROOT / "03_结果"
CAPS = {"≤1×": 1.0, "≤10×": 10.0}


def cost(X0, act):
    p0 = np.maximum(X0.IN_PKTS.to_numpy(float), 1)
    d0 = X0.FLOW_DURATION_MILLISECONDS.to_numpy(float) + 1000
    return np.maximum(np.asarray(act["dp"], float) / p0, np.asarray(act["dt"], float) / d0)


def iter_pgd(pipe, X0, thr, setting, steps, step_size, rng):
    mu, sd, mlp = atk05.mlp_parts(pipe)
    feats = list(X0.columns)
    n = len(X0)
    z0 = (np.log1p(np.clip(X0.to_numpy(np.float64), 0, None)) - mu) / sd
    z = z0.copy()
    best = {c: np.full(n, np.inf) for c in CAPS}        # 每个代价上限下的最低分数
    for t in range(steps):
        _, g = mlp_grad(z, mlp)
        z = z - step_size * np.sign(g) + (rng.normal(0, 0.01, z.shape) if t % 10 == 9 else 0)
        A = pd.DataFrame(np.expm1(z * sd + mu), columns=feats, index=X0.index)
        act = actions_from_adv(X0, A, setting)
        P = apply_actions(X0, act, setting)[feats]
        s = pipe.predict_proba(P)[:, 1]
        c = cost(X0, act)
        for name, cap in CAPS.items():
            ok = c <= cap + 1e-9
            best[name] = np.where(ok, np.minimum(best[name], s), best[name])
        z = (np.log1p(np.clip(P.to_numpy(np.float64), 0, None)) - mu) / sd   # 从投影点继续
    return {name: float((best[name] <= thr).mean()) for name in CAPS}


def mlp_grad(z, mlp):
    return atk05.mlp_logit_grad(z, mlp)


def main(src, seed, steps, n):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    d = apply_split(pd.read_pickle(PROC / f"{src}.pkl"), "random", seed=seed)
    te = d[(d.split == "test") & (d.Label == 1)]
    b = joblib.load(MOD / f"{src}_RAW_MLP_s{seed}.joblib")
    model, feats, thr = b["model"], b["features"], b["threshold"]
    det = te[feats][model.predict_proba(te[feats])[:, 1] > thr]
    X0 = det.iloc[rng.choice(len(det), size=min(n, len(det)), replace=False)]   # 与 09 脚本 MLP 的抽样相同
    rows = []
    for st in ("STRICT", "LOOSE"):
        for ss in (0.05, 0.2):
            r = iter_pgd(model, X0, thr, st, steps, ss, np.random.default_rng(seed + 1))
            for cname, v in r.items():
                rows.append({"源": src, "种子": seed, "模型": "MLP", "阈值": thr, "方式": f"(C) 迭代投影 PGD｜{steps} 步｜步长 {ss}",
                             "设定": st, "代价上限": cname, "样本数": len(X0), "约束内成功率": v})
            print(f"  {src} s{seed} MLP {st} step {ss}: ≤1× {r['≤1×']:.3f} ≤10× {r['≤10×']:.3f}", flush=True)
    out = RES / f"C_iterpgd_{src}_s{seed}.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"已写入 {out}，用时 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    main(a.src, a.seed, a.steps, a.n)
