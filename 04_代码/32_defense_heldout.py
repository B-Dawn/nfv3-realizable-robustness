"""
32_defense_heldout.py
RQ3 扩展（回应独立审稿 M8、M9）：留出动作评估 + 更多种子。
在 14 脚本的基础上（同一训练集、同一 N_AUG 条源攻击流、同一随机数序列，因此 D0–D3 与 14 脚本逐项相同）新增：
  D2s 约束内随机增强（只用 STRICT 动作：追加包/字节 + 延长时长）
  D3s 约束内对抗训练（只用 STRICT 动作的分数型搜索）
评估设定（自适应攻击，针对每个防御模型重新搜索）：
  STRICT、LOOSE：与 14 脚本相同；对 D2s/D3s 而言 LOOSE 中的 TTL/标志/窗口动作是训练时未见过的"留出动作"；
  STRICT_R、LOOSE_R：29 脚本的收紧动作空间（现实 TTL、仅 PSH/URG、服务器 ACK、DoS 不放慢），
    服务器 ACK 改变的反向特征对所有防御都是未见过的。
用法：python 04_代码/32_defense_heldout.py <源> --seed s
输出：03_结果/V_def_<源>_s<seed>.csv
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
from nfv3_constraints import apply_split, check  # noqa: E402


def _load(name, fname):
    s = importlib.util.spec_from_file_location(name, HERE / fname)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


p14 = _load("p14", "14_adv_training.py")
real = _load("real", "29_realistic_search.py")
atk = p14.atk
MOD, RES, PROC = p14.MOD, p14.RES, p14.PROC


def aug_random_s(X, rng, setting):
    X = X.reset_index(drop=True)
    act = atk.sample_actions(X, rng, setting, 10.0)
    return atk.build(X, act, setting)


def aug_adv_s(X, model, feats, rng, setting):
    X = X.reset_index(drop=True)
    n, per = len(X), 100
    rep = X.loc[X.index.repeat(per)].reset_index(drop=True)
    act = atk.sample_actions(rep, rng, setting, 10.0)
    Y = atk.build(rep, act, setting)
    s = model.predict_proba(Y[feats])[:, 1].reshape(n, per)
    j = s.argmin(axis=1)
    pick = np.arange(n) * per + j
    cur = {k: v[pick] for k, v in act.items()}
    cur_s = s[np.arange(n), j]
    for _ in range(10):
        rep2 = X.loc[X.index.repeat(atk.LAM)].reset_index(drop=True)
        par = {k: np.repeat(v, atk.LAM) for k, v in cur.items()}
        m = atk.mutate(par, rep2, rng, setting)
        Y2 = atk.build(rep2, m, setting)
        s2 = model.predict_proba(Y2[feats])[:, 1].reshape(n, atk.LAM)
        j2 = s2.argmin(axis=1)
        better = s2[np.arange(n), j2] < cur_s
        sel = np.arange(n) * atk.LAM + j2
        for k in cur:
            cur[k] = np.where(better, m[k][sel], cur[k])
        cur_s = np.where(better, s2[np.arange(n), j2], cur_s)
    return atk.build(X, cur, setting)


def main(src, seed):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    d = apply_split(pd.read_pickle(PROC / f"{src}.pkl"), "random", seed=seed)
    allf = [c for c in d.columns if c not in p14.NON_FEAT]
    b04 = p14.trn.b04
    tr = b04.cap(d[d.split == "train"], b04.N_TRAIN, seed)
    va = d[d.split == "val"]
    te = b04.cap(d[d.split == "test"], b04.N_TEST, seed)
    te_att_full = d[(d.split == "test") & (d.Label == 1)]
    te_att = te_att_full[allf]
    tr_att = tr[tr.Label == 1][allf]
    base_X = tr[allf].reset_index(drop=True)
    base_y = tr.Label.to_numpy()
    rows = []
    for mname in ("MLP", "RF", "XGB"):
        b0 = joblib.load(MOD / f"{src}_RAW_{mname}_s{seed}.joblib")
        m0, feats = b0["model"], b0["features"]
        src_rows = tr_att.iloc[rng.choice(len(tr_att), size=min(p14.N_AUG, len(tr_att)), replace=False)]
        t1 = time.time()
        # 与 14 脚本完全相同的随机数消耗顺序
        Xa1 = p14.aug_noise(src_rows, rng)
        Xa2 = p14.aug_random(src_rows, rng)
        Xa3, _ = p14.aug_adversarial(src_rows, m0, feats, rng)
        Xa1b = p14.aug_unconstrained_adversarial(src_rows, m0, feats, np.random.default_rng(seed + 2000))
        # 新增：只用 STRICT 动作（独立随机数流，不影响上面的序列）
        r2 = np.random.default_rng(seed + 3000)
        Xa2s = aug_random_s(src_rows, r2, "STRICT")
        Xa3s = aug_adv_s(src_rows, m0, feats, r2, "STRICT")
        augs = {"D1": Xa1, "D1b": Xa1b, "D2": Xa2, "D3": Xa3, "D2s": Xa2s, "D3s": Xa3s}
        viol = {k: float(np.mean(np.any(list(check(v).values()), axis=0))) for k, v in augs.items()}
        defenses = {"D0": m0}
        for key, Xa in augs.items():
            path = MOD / f"{src}_{key}_{mname}_s{seed}.joblib"
            if path.exists():
                m = joblib.load(path)["model"]
            else:
                m = p14.trn.models(seed)[mname]
                Xt = pd.concat([base_X[feats], Xa[feats]], ignore_index=True)
                yt = np.concatenate([base_y, np.ones(len(Xa), dtype=int)])
                m.fit(Xt, yt)
                joblib.dump({"model": m, "features": feats, "seed": seed, "defense": key}, path)
            defenses[key] = m
        print(f"  {src} s{seed} {mname}: 增强与训练 {time.time() - t1:.0f}s；违反率 "
              + " ".join(f"{k} {v:.0%}" for k, v in viol.items()), flush=True)
        for name, m in defenses.items():
            thrs = p14.thresholds(m, feats, va)
            sc = m.predict_proba(te[feats])[:, 1]
            y = te.Label.to_numpy()
            det = {"AUROC": roc_auc_score(y, sc), "TPR|FPR 1.0%": float((sc[y == 1] > thrs["FPR 1.0%"]).mean())}
            s_att = m.predict_proba(te_att[feats])[:, 1]
            pool = te_att[s_att > max(thrs.values())]
            arng = np.random.default_rng(seed + 1000)
            X0 = pool.iloc[arng.choice(len(pool), size=min(p14.N_EVAL, len(pool)), replace=False)] if len(pool) else pool
            if not len(X0):
                continue
            for setting in ("STRICT", "LOOSE", "STRICT_R", "LOOSE_R"):
                if setting.endswith("_R"):
                    Xr = X0.copy()
                    Xr[real.DOS_COL] = real.is_dos(te_att_full.loc[X0.index, "Attack"])
                    hard, sb, v = real.ad.run(m, feats, thrs, Xr, setting, np.random.default_rng(seed + 1000))
                else:
                    hard, sb, v = atk.run(m, feats, thrs, X0, setting, arng)
                for t in thrs:
                    for cap in atk.CAPS_REPORT:
                        rows.append({"源": src, "种子": seed, "模型": mname, "防御": name,
                                     "增强样本违反率": viol.get(name, np.nan), **det, "设定": setting, "工作点": t,
                                     "代价上限": f"≤{cap:g}×", "攻击样本数": len(X0),
                                     "判决型成功率": hard[t][cap], "分数型成功率": sb[t][cap], "构造流违反率": v})
        print(f"    {src} s{seed} {mname} 评估完成（累计 {time.time() - t0:.0f}s）", flush=True)
    rep = pd.DataFrame(rows)
    out = RES / f"V_def_{src}_s{seed}.csv"
    rep.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"构造流最大违反率 {rep['构造流违反率'].max()}；已写入 {out}，用时 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.src, a.seed)
