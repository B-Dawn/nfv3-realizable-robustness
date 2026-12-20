"""
35_strong_verify.py
复核"几乎从未被绕过"的结论是否只是攻击预算不足造成的。

对正文报告接近 0 的配置，用远大于原攻击（每流约 900 次查询）的预算重新攻击同一批流：
  STRICT：动作只有 (追加包数 dp, 包大小 size, 延时 dt) 三维，代价上限 ≤1× 内做穷举网格
          （dp: 0 + 15 个对数等距整数；size: 8 个对数等距值；dt: 0 + 15 个对数等距值，约 1,936 点），
          再从每流网格中分数最低的 10 个点出发各爬山 30 轮 × 20 个变异（约 6,000 次）。
  LOOSE ：维度更高不能穷举，改为 5,000 次随机采样 + 10 个起点 × 30 轮 × 20 变异的爬山。
所有构造流仍用 check() 复核。代价上限固定 ≤1×（正文结论所用的预算）。

用法：python 04_代码/35_strong_verify.py <源> --variant RAW --models MLP,RF,XGB --settings STRICT --seeds 0,1,2
输出：03_结果/Y_strong_<源>_<variant>_<setting>_s<seed>.csv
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
spec = importlib.util.spec_from_file_location("ad", HERE / "11_adaptive_search.py")
ad = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ad)
from nfv3_constraints import apply_split, check  # noqa: E402
from nfv3_projection import HDR_OTHER, HDR_TCP, MTU  # noqa: E402

ROOT = HERE.parent
PROC, RES, MOD = ROOT / "01_数据" / "processed", ROOT / "03_结果", ROOT / "05_模型"
NON_FEAT = {"Label", "Attack", "split", "FLOW_START_MILLISECONDS"}
FPRS = [0.001, 0.01, 0.05]
CAP = 1.0
N_START, ROUNDS, LAM = 10, 30, 20
N_RAND_LOOSE = 5000
CHUNK = 25


def grid_actions(X):
    """每行原流展开成 STRICT 网格动作；返回 (行索引, 动作字典)。"""
    p0 = np.maximum(X.IN_PKTS.to_numpy(float), 1)
    d0 = X.FLOW_DURATION_MILLISECONDS.to_numpy(float) + 1000
    tcp = np.round(X.PROTOCOL.to_numpy()) == 6
    hdr = np.where(tcp, HDR_TCP, HDR_OTHER)
    idx, dp, size, dt = [], [], [], []
    for i in range(len(X)):
        dps = np.unique(np.round(np.geomspace(1, max(CAP * p0[i], 1), 15)))
        dps = np.concatenate([[0], dps[dps <= CAP * p0[i]]])
        sizes = np.geomspace(hdr[i], MTU, 8)
        dts = np.concatenate([[0], np.geomspace(1, CAP * d0[i], 15)])
        for a in dps:
            for s in (sizes if a > 0 else sizes[:1]):
                for t in dts:
                    idx.append(i); dp.append(a); size.append(s); dt.append(t)
    return np.array(idx), {"dp": np.array(dp, float), "size": np.array(size, float), "dt": np.array(dt, float)}


def score_batch(model, feats, X0, idx, act, setting, thrs, best, viol):
    rep = X0.iloc[idx].reset_index(drop=True)
    Y = ad.build(rep, act, setting)
    s = model.predict_proba(Y[feats])[:, 1]
    c = ad.cost(rep, act)
    v = check(Y)
    viol[0] += len(Y); viol[1] += int(np.any(list(v.values()), axis=0).sum())
    ok_c = c <= CAP + 1e-12
    for t, thr in thrs.items():
        hit = ok_c & (s <= thr)
        if hit.any():
            best[t][np.unique(idx[hit])] = True
    return s, c


def attack_chunk(model, feats, X0, setting, thrs, rng, viol):
    n = len(X0)
    best = {t: np.zeros(n, bool) for t in thrs}
    minscore = np.full(n, np.inf)
    if setting == "STRICT":
        idx, act = grid_actions(X0)
    else:
        idx = np.repeat(np.arange(n), N_RAND_LOOSE)
        act = ad.sample_actions(X0.iloc[idx].reset_index(drop=True), rng, setting, CAP)
    s, c = score_batch(model, feats, X0, idx, act, setting, thrs, best, viol)
    s = np.where(c <= CAP + 1e-12, s, np.inf)
    np.minimum.at(minscore, idx, s)
    # 每流取分数最低的 N_START 个点作为爬山起点
    order = np.lexsort((s, idx))
    starts = []
    pos = np.searchsorted(idx[order], np.arange(n))
    for i in range(n):
        starts.extend(order[pos[i]:pos[i] + N_START])
    starts = np.array(starts)
    sidx = idx[starts]
    cur = {k: v[starts] for k, v in act.items()}
    cur_s = s[starts]
    m_n = len(sidx)
    for _ in range(ROUNDS):
        ridx = np.repeat(sidx, LAM)
        rep = X0.iloc[ridx].reset_index(drop=True)
        par = {k: np.repeat(v, LAM) for k, v in cur.items()}
        m = ad.mutate(par, rep, rng, setting, cap=CAP)
        s2, c2 = score_batch(model, feats, X0, ridx, m, setting, thrs, best, viol)
        s2 = np.where(c2 <= CAP + 1e-12, s2, np.inf)
        np.minimum.at(minscore, ridx, s2)
        s2m = s2.reshape(m_n, LAM)
        j = s2m.argmin(axis=1)
        better = s2m[np.arange(m_n), j] < cur_s
        sel = np.arange(m_n) * LAM + j
        for k in cur:
            cur[k] = np.where(better, m[k][sel], cur[k])
        cur_s = np.where(better, s2m[np.arange(m_n), j], cur_s)
    nq = len(idx) + ROUNDS * LAM * m_n
    return best, minscore, nq


def main(src, variant, models, settings, seeds, n):
    d0 = pd.read_pickle(PROC / f"{src}.pkl")
    for seed in seeds:
        d = apply_split(d0, "random", seed=seed)
        allf = [c for c in d.columns if c not in NON_FEAT]
        te = d[(d.split == "test") & (d.Label == 1)][allf]
        va = d[d.split == "val"]
        for setting in settings:
            rows = []
            for mname in models:
                t0 = time.time()
                b = joblib.load(MOD / f"{src}_{variant}_{mname}_s{seed}.joblib")
                model, feats = b["model"], b["features"]
                ben = model.predict_proba(va[feats])[:, 1][va.Label.to_numpy() == 0]
                thrs = {f"FPR {f:.1%}": float(np.quantile(ben, 1 - f)) for f in FPRS}
                thrs["默认 0.5"] = 0.5
                # 与 11 脚本完全相同的抽样：同一 rng 种子、同一被检出集合
                rng = np.random.default_rng(seed)
                s_te = model.predict_proba(te[feats])[:, 1]
                det = te[s_te > max(thrs.values())]
                X0 = det.iloc[rng.choice(len(det), size=min(n, len(det)), replace=False)]
                rng = np.random.default_rng(10_000 + seed)
                viol = [0, 0]
                hits = {t: [] for t in thrs}
                mins, nqs = [], 0
                for a in range(0, len(X0), CHUNK):
                    best, ms, nq = attack_chunk(model, feats, X0.iloc[a:a + CHUNK], setting, thrs, rng, viol)
                    for t in thrs:
                        hits[t].append(best[t])
                    mins.append(ms); nqs += nq
                mins = np.concatenate(mins)
                for t, thr in thrs.items():
                    rows.append({"源": src, "变体": variant, "种子": seed, "模型": mname, "设定": setting,
                                 "工作点": t, "阈值": thr, "代价上限": "≤1×", "样本数": len(X0),
                                 "每流平均查询": nqs / len(X0),
                                 "强攻击成功率": float(np.concatenate(hits[t]).mean()),
                                 "最低分中位数": float(np.median(mins)),
                                 "构造流违反率": viol[1] / max(viol[0], 1)})
                r1 = [r for r in rows if r["模型"] == mname and r["工作点"] == "FPR 1.0%"][0]
                print(f"{src} {variant} s{seed} {mname} {setting}: 每流 {nqs/len(X0):.0f} 次查询，"
                      f"FPR1% 成功率 {r1['强攻击成功率']:.3f}，违反率 {r1['构造流违反率']:.4f}（{time.time()-t0:.0f}s）", flush=True)
            out = RES / f"Y_strong_{src}_{variant}_{setting}_s{seed}.csv"
            pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--variant", default="RAW")
    ap.add_argument("--models", default="MLP,RF,XGB")
    ap.add_argument("--settings", default="STRICT")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    main(a.src, a.variant, a.models.split(","), a.settings.split(","), [int(s) for s in a.seeds.split(",")], a.n)
