"""
23_tabpfn_aicl_compare.py
新稿 A 核心对比：两种"只改上下文、不改权重"的加固，在同一批攻击流上配对比较（需 GPU；CPU 只用于 --smoke 自检）。

模型（同一进程内全部构建，攻击同一批流 X0）：
  RF-ctx            随机森林，训练集 = 原上下文 C（ctx 条）
  RF-hard / RF-aicl 随机森林，训练集 = 下面两种加固后的上下文（检验"加固是否只对上下文学习模型有效"）
  TabPFN            原上下文
  TabPFN-hard       随机可实现扰动加固（本文方法）：在 C 中随机选 m 条攻击流，原地替换为施加 STRICT 随机动作后的版本；
                    不查询任何模型，一次生成。
  TabPFN-noise / RF-noise  对照：同样的攻击流加不受约束的随机噪声（幅度逐条匹配），检验"可实现"是否重要
  TabPFN-aicl       AICL 基线（Djilani et al., arXiv 2506.02978 的思路，改为本文的黑盒查询攻击 + 网络流约束）：
                    C 分 5 折，每折以其余 4 折为上下文拟合 TabPFN，用分数型攻击（代价 ≤ cap）对本折中被选中的攻击流
                    构造对抗版本并原地替换；扰动始终从干净版本出发；重复 epochs 轮。被选中的攻击流与 TabPFN-hard 相同（m 条）。

评估：
  - 阈值：各模型自身验证集良性流分位数（FPR 0.1%/1%/5%）与默认 0.5；
  - 攻击流 X0：测试集攻击流中，被全部模型在 1%/5%/0.5 三个工作点都检出的流，随机抽 n 条（配对比较）；
  - 攻击：11 脚本 run()（判决型随机搜索 + 分数型爬山），STRICT 与 LOOSE 两种设定；LOOSE 含加固时没见过的动作（TTL/窗口/标志），
    用于检验泛化；攻击直接查询被测（已加固）模型，即自适应黑盒评估；--strong 把查询预算提高到约 3.3 倍。
  - 记录两种加固的构造耗时与模型查询次数（hard 为 0）。
用法（项目根目录）：
  python 04_代码/23_tabpfn_aicl_compare.py --src NF-ToN-IoT-v3 --seed 0 --device cuda [--m 200] [--n 50] [--neval 5000] [--epochs 1] [--strong]
  python 04_代码/23_tabpfn_aicl_compare.py --smoke     （CPU 小规模自检：只验证代码能跑通、约束违反为 0，数字无意义）
输出：03_结果/T_aicl_<源>_s<种子>[_strong].csv（汇总）与 T_aicl_flows_<...>.csv（逐流最小成功代价，inf=未成功，用于配对 McNemar 检验）
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from nfv3_constraints import apply_split, check  # noqa: E402

_spec = importlib.util.spec_from_file_location("pilot", HERE / "20_tabpfn_pilot.py")
pl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pl)
ad = pl.ad


class TabWrap:
    """TabPFN 分批推理，并统计查询行数。"""

    def __init__(self, m, bs=2000):
        self.m, self.bs, self.queries = m, bs, 0

    def predict_proba(self, X):
        A = np.asarray(X, dtype=np.float32)
        self.queries += len(A)
        return np.vstack([self.m.predict_proba(A[i:i + self.bs]) for i in range(0, len(A), self.bs)])


_TRK = {}


class _CapTracker(ad.Tracker):
    """记录 run() 内部的 Tracker，以便保存逐条攻击流的最小成功代价（用于配对检验）。"""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        _TRK["last"] = self


ad.Tracker = _CapTracker  # run() 在 11 脚本命名空间中查找 Tracker


def n_viol(Y):
    v = check(Y)
    return int(np.any(list(v.values()), axis=0).sum())


def craft(model, feats, X0, setting, rng, cap, q_rand=500, rounds=20, lam=20):
    """分数型黑盒攻击（同 11 脚本 run 的搜索方式），只接受代价 ≤ cap 的动作，返回分数最低的对抗流。"""
    X0 = X0.reset_index(drop=True)
    n = len(X0)
    per = max(1, q_rand // len(ad.LEVELS))
    rep = X0.loc[X0.index.repeat(per * len(ad.LEVELS))].reset_index(drop=True)
    caps = np.minimum(np.tile(np.repeat(ad.LEVELS, per), n), cap)
    act = ad.sample_actions(rep, rng, setting, caps)
    s = model.predict_proba(ad.build(rep, act, setting)[feats])[:, 1]
    s = np.where(ad.cost(rep, act) <= cap + 1e-12, s, np.inf).reshape(n, -1)
    j = s.argmin(axis=1)
    pick = np.arange(n) * s.shape[1] + j
    cur = {k: v[pick] for k, v in act.items()}
    cur_s = s[np.arange(n), j]
    for _ in range(rounds):
        rep2 = X0.loc[X0.index.repeat(lam)].reset_index(drop=True)
        m = ad.mutate({k: np.repeat(v, lam) for k, v in cur.items()}, rep2, rng, setting, cap=cap)
        s2 = model.predict_proba(ad.build(rep2, m, setting)[feats])[:, 1]
        s2 = np.where(ad.cost(rep2, m) <= cap + 1e-12, s2, np.inf).reshape(n, lam)
        j = s2.argmin(axis=1)
        better = s2[np.arange(n), j] < cur_s
        sel = np.arange(n) * lam + j
        for k in cur:
            cur[k] = np.where(better, m[k][sel], cur[k])
        cur_s = np.where(better, s2[np.arange(n), j], cur_s)
    return ad.build(X0, cur, setting), cur_s, ad.cost(X0, cur)


def harden_random(Xc, yc, chosen, seed):
    """本文方法：被选中的攻击流原地替换为 STRICT 随机可实现扰动版本（代价上限从 LEVELS 均匀选），不查询模型。"""
    rng = np.random.default_rng(seed + 300)
    X = Xc.copy()
    src = Xc.iloc[chosen].reset_index(drop=True)
    act = ad.sample_actions(src, rng, "STRICT", rng.choice(ad.LEVELS, size=len(src)))
    Y = ad.build(src, act, "STRICT")
    X.iloc[chosen] = Y[Xc.columns].to_numpy()
    return X, n_viol(Y)


def harden_noise(Xc, Xh, chosen, seed):
    """对照：同样的攻击流加"不受约束"的随机噪声，噪声幅度（按上下文标准差标准化后的 L2 范数）逐条与随机可实现扰动相同。
    不经过动作空间，通常违反网络约束——用来检验"可实现"本身是否重要。"""
    rng = np.random.default_rng(seed + 600)
    sd = Xc.std(axis=0).replace(0, 1.0).to_numpy()
    delta = (Xh.iloc[chosen].to_numpy() - Xc.iloc[chosen].to_numpy()) / sd
    norm = np.linalg.norm(delta, axis=1, keepdims=True)
    g = rng.normal(size=delta.shape)
    g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
    X = Xc.copy()
    X.iloc[chosen] = Xc.iloc[chosen].to_numpy() + g * norm * sd
    return X, n_viol(X.iloc[chosen])


def harden_aicl(new_tab, Xc, yc, chosen, seed, cap, epochs, folds, attack_kw):
    """AICL 基线（黑盒版）：分折，以其余折为上下文拟合 TabPFN，攻击本折被选中的攻击流（从干净版本出发），原地替换。"""
    rng = np.random.default_rng(seed + 400)
    X = Xc.copy()
    fold = rng.integers(0, folds, len(Xc))
    queries, bad = 0, 0
    for ep in range(epochs):
        for f in range(folds):
            tgt = chosen[fold[chosen] == f]
            if not len(tgt):
                continue
            ctx = fold != f
            m = new_tab()
            m.fit(X[ctx].to_numpy(np.float32), yc[ctx])
            w = TabWrap(m)
            Xadv, _, _ = craft(w, list(Xc.columns), Xc.iloc[tgt], "STRICT", rng, cap, **attack_kw)
            bad += n_viol(Xadv)
            X.iloc[tgt] = Xadv[Xc.columns].to_numpy()
            queries += w.queries
            print(f"  AICL 第 {ep + 1} 轮 第 {f + 1}/{folds} 折：替换 {len(tgt)} 条，累计查询 {queries}", flush=True)
    return X, queries, bad


def main(a):
    t0 = time.time()
    src, seed = a.src, a.seed
    d = apply_split(pd.read_pickle(ad.PROC / f"{src}.pkl"), "random", seed=seed)
    allf = [c for c in d.columns if c not in ad.NON_FEAT]
    tr, va, te = d[d.split == "train"], d[d.split == "val"], d[d.split == "test"]
    C = pl.strat_sample(tr, a.ctx, seed)
    V = pl.strat_sample(va, a.neval, seed + 1)
    T = pl.strat_sample(te, a.neval, seed + 2)
    te_att = T[T.Label == 1][allf]
    Xc, yc = C[allf].astype(np.float64).reset_index(drop=True), C.Label.to_numpy()  # 统一 float，便于原地替换
    att = np.where(yc == 1)[0]
    chosen = np.sort(np.random.default_rng(seed + 500).choice(att, size=min(a.m, len(att)), replace=False))
    print(f"{src} s{seed}：上下文 {len(Xc)}（攻击 {len(att)}），加固替换 {len(chosen)} 条攻击流，验证/测试各 {a.neval}", flush=True)

    # ---- 两种加固 ----
    t1 = time.time()
    Xh, vh = harden_random(Xc, yc, chosen, seed)
    t_hard = time.time() - t1
    print(f"随机可实现扰动加固：{t_hard:.1f}s，0 次模型查询，约束违反 {vh}（必须为 0）", flush=True)
    base_tab, _ = pl.load_tabpfn(seed, "fit_with_cache", a.device)

    def new_tab():
        try:
            return clone(base_tab)
        except Exception as e:  # clone 不可用时重新加载（较慢但等价）
            print(f"  clone 失败（{type(e).__name__}），改为重新加载", flush=True)
            return pl.load_tabpfn(seed, "fit_with_cache", a.device)[0]
    attack_kw = dict(q_rand=a.aicl_q, rounds=a.aicl_rounds, lam=20)
    t1 = time.time()
    Xa, q_aicl, va_bad = harden_aicl(new_tab, Xc, yc, chosen, seed, a.cap, a.epochs, 5, attack_kw)
    t_aicl = time.time() - t1
    print(f"AICL 加固：{t_aicl:.1f}s，{q_aicl} 次模型查询，约束违反 {va_bad}（必须为 0）", flush=True)
    if vh or va_bad:
        raise SystemExit("加固样本违反约束，停止")
    Xn, vn = harden_noise(Xc, Xh, chosen, seed)
    print(f"无约束噪声对照：{len(chosen)} 条中 {vn} 条违反网络约束（预期大量违反，这是对照的用意）", flush=True)

    # ---- 构建全部模型 ----
    models = {}
    for name, X in (("RF-ctx", Xc), ("RF-hard", Xh), ("RF-aicl", Xa), ("RF-noise", Xn)):
        models[name] = RandomForestClassifier(n_estimators=100, max_depth=20, n_jobs=-1, random_state=seed).fit(X, yc)
    for name, X in (("TabPFN", Xc), ("TabPFN-hard", Xh), ("TabPFN-aicl", Xa), ("TabPFN-noise", Xn)):
        m = new_tab()
        m.fit(X.to_numpy(np.float32), yc)
        models[name] = TabWrap(m)

    # ---- 检测与阈值 ----
    thr_all, det_masks, info, thr_ci = {}, {}, {}, {}
    bs_rng = np.random.default_rng(seed + 900)
    for name, mdl in models.items():
        t1 = time.time()
        sv = mdl.predict_proba(V[allf])[:, 1]
        st = mdl.predict_proba(T[allf])[:, 1]
        sa = mdl.predict_proba(te_att)[:, 1]
        ben = sv[V.Label.to_numpy() == 0]
        thrs = {f"FPR {f:.1%}": float(np.quantile(ben, 1 - f)) for f in ad.FPRS}
        thrs["默认 0.5"] = 0.5
        thr_all[name] = thrs
        boot = np.array([np.quantile(bs_rng.choice(ben, size=len(ben), replace=True), [1 - f for f in ad.FPRS]) for _ in range(200)])
        thr_ci[name] = {f"FPR {f:.1%}": (float(np.quantile(boot[:, k], 0.025)), float(np.quantile(boot[:, k], 0.975)))
                        for k, f in enumerate(ad.FPRS)}
        thr_ci[name]["默认 0.5"] = (0.5, 0.5)
        det_masks[name] = sa > max(thrs["FPR 1.0%"], thrs["FPR 5.0%"], thrs["默认 0.5"])
        auc = roc_auc_score(T.Label, st)
        tpr1 = float((st[T.Label.to_numpy() == 1] > thrs["FPR 1.0%"]).mean())
        info[name] = (auc, tpr1)
        lo, hi = thr_ci[name]["FPR 1.0%"]
        print(f"[{name}] AUROC {auc:.4f}，1% 误报率下检出率 {tpr1:.3f}，1% 阈值 {thrs['FPR 1.0%']:.3f}（95% 自助区间 {lo:.3f}–{hi:.3f}，"
              f"良性验证流 {len(ben)} 条）（{time.time() - t1:.0f}s）", flush=True)
    # 选流：被未加固 TabPFN 在 1%/5%/0.5 三个工作点检出（不要求全部模型检出，避免只留下最容易检测的流）
    pool = te_att[det_masks["TabPFN"]]
    n_all = int(np.all(list(det_masks.values()), axis=0).sum())
    rng = np.random.default_rng(seed)
    X0 = pool.iloc[rng.choice(len(pool), size=min(a.n, len(pool)), replace=False)]
    print(f"被未加固 TabPFN 检出的测试攻击流 {len(pool)} 条（其中被全部模型检出 {n_all} 条），抽取 {len(X0)} 条作为配对攻击集；"
          f"其他模型若本来就漏检某条流，该流在该模型上计为代价 0 即绕过", flush=True)
    if not len(X0):
        raise SystemExit("没有可攻击的流（smoke 模式下可调大 neval）")

    # ---- 迁移攻击：在替代模型上构造对抗流，直接拿去测各模型（检验是否为"攻击找不到方向"的假鲁棒） ----
    trans = []
    for src_name in ("TabPFN", "RF-ctx"):
        for cap in (1.0, 10.0):
            t1 = time.time()
            Xt, _, ct = craft(models[src_name], allf, X0, "STRICT", np.random.default_rng(seed + 11), cap,
                              q_rand=ad.Q_RAND, rounds=ad.ROUNDS, lam=ad.LAM)
            vt = n_viol(Xt)
            for name, mdl in models.items():
                sc = mdl.predict_proba(Xt[allf])[:, 1]
                for t, thr in thr_all[name].items():
                    trans.append({"源": src, "种子": seed, "替代模型": src_name, "构造代价上限": f"≤{cap:g}×", "目标模型": name,
                                  "工作点": t, "迁移成功率": float(((sc <= thr) & (ct <= cap + 1e-12)).mean()),
                                  "攻击流数": len(X0), "构造流违反数": vt})
            print(f"  迁移样本：替代模型 {src_name}，代价 ≤{cap:g}×，约束违反 {vt}（{time.time() - t1:.0f}s）", flush=True)

    # ---- 攻击 ----
    if a.strong:
        ad.Q_RAND, ad.ROUNDS, ad.LAM = 1500, 60, 20
    rows, flows = [], []
    for name, mdl in models.items():
        for setting in ("STRICT", "LOOSE"):
            t1 = time.time()
            hard, sb, viol = ad.run(mdl, allf, thr_all[name], X0, setting, np.random.default_rng(seed + 7))
            trk = _TRK["last"]
            for t in thr_all[name]:
                for i, fid in enumerate(X0.index):
                    flows.append({"模型": name, "设定": setting, "工作点": t, "流": int(fid), "最小成功代价": float(trk.best[t][i])})
            for t, thr in thr_all[name].items():
                for cap in ad.CAPS_REPORT:
                    rows.append({"源": src, "种子": seed, "模型": name, "设定": setting, "工作点": t, "阈值": thr,
                                 "阈值CI低": thr_ci[name][t][0], "阈值CI高": thr_ci[name][t][1],
                                 "代价上限": f"≤{cap:g}×", "攻击流数": len(X0), "攻击强度": "strong" if a.strong else "normal",
                                 "AUROC": info[name][0], "TPR@FPR1%": info[name][1],
                                 "判决型成功率": hard[t][cap], "分数型成功率": sb[t][cap], "构造流违反率": viol,
                                 "加固条数": len(chosen), "hard耗时s": t_hard, "aicl耗时s": t_aicl, "aicl查询数": q_aicl})
            f1 = sb["FPR 1.0%"]
            print(f"  [{name}] {setting}：FPR1% 分数型 ≤0.1× {f1[0.1]:.0%} / ≤1× {f1[1.0]:.0%} / ≤10× {f1[10.0]:.0%}，"
                  f"违反率 {viol:.4%}（{time.time() - t1:.0f}s）", flush=True)
    rep = pd.DataFrame(rows)
    out = ad.RES / (f"T_aicl_{src}_s{seed}{'_strong' if a.strong else ''}{f'_ep{a.epochs}' if a.epochs != 1 else ''}"
                    f"{'_smoke' if a.smoke else ''}.csv")
    rep.to_csv(out, index=False, encoding="utf-8-sig")
    fl = pd.DataFrame(flows).assign(源=src, 种子=seed)
    fl.to_csv(out.with_name(out.stem.replace("T_aicl_", "T_aicl_flows_") + ".csv"), index=False, encoding="utf-8-sig")
    tr_df = pd.DataFrame(trans)
    tr_df.to_csv(out.with_name(out.stem.replace("T_aicl_", "T_aicl_transfer_") + ".csv"), index=False, encoding="utf-8-sig")
    print("\n迁移攻击成功率（1% 误报率，STRICT）：")
    print(tr_df[tr_df["工作点"] == "FPR 1.0%"].pivot_table(index=["替代模型", "构造代价上限"], columns="目标模型",
                                                           values="迁移成功率", sort=False).round(2).to_string())
    pd.set_option("display.width", 220)
    for t in ("FPR 1.0%", "FPR 5.0%"):
        v = rep[rep["工作点"] == t].pivot_table(index=["设定", "模型"], columns="代价上限", values="分数型成功率", sort=False)
        print(f"\n{t} 误报率工作点下分数型绕过率（直接攻击）：")
        print(v.round(2).to_string())
    print(f"构造流最大违反率：{rep['构造流违反率'].max()}（必须为 0）")
    print(f"已写入 {out}，总用时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="NF-ToN-IoT-v3", choices=ad.DATASETS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=1000)
    ap.add_argument("--m", type=int, default=200, help="加固替换的攻击流条数（两种加固相同）")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--neval", type=int, default=5000)
    ap.add_argument("--cap", type=float, default=10.0, help="AICL 构造对抗样本的代价上限")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--aicl-q", type=int, default=500)
    ap.add_argument("--aicl-rounds", type=int, default=20)
    ap.add_argument("--strong", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--smoke", action="store_true", help="CPU 小规模自检")
    a = ap.parse_args()
    if a.smoke:
        a.ctx, a.m, a.n, a.neval, a.aicl_q, a.aicl_rounds = 300, 30, 2, 600, 25, 1
        ad.Q_RAND, ad.ROUNDS, ad.LAM = 25, 1, 5
    main(a)
