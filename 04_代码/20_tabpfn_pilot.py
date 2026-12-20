"""
20_tabpfn_pilot.py
新稿 A 试点：表格基础模型（TabPFN-2）作为 NetFlow 检测器，在可实现动作空间攻击下的表现。

用法（项目根目录）：python 04_代码/20_tabpfn_pilot.py [--src NF-UNSW-NB15-v3] [--seed 0] [--ctx 1000] [--n 50] [--budget 1500] [--neval 20000] [--fit-mode fit_with_cache] [--device cpu|cuda]
输入：01_数据/processed/<源>.pkl；05_模型/<源>_RAW_RF_s<seed>.joblib（TNSM 正式模型，作对照）
输出：03_结果/S_tabpfn_pilot_<源>_s<seed>.csv

步骤：
1. 环境：打印 tabpfn / torch 版本；加载 TabPFN-2 权重（Apache-2.0 + 署名要求，无需登录）。
2. 上下文：从训练集按攻击类型分层抽 ctx 条（默认 1000，CPU 建议上限）作为 TabPFN 的上下文；
   同一批 ctx 条也训练一个 RF（RF-ctx），用于"同等数据量"对照；另加载 TNSM 的 RF（30 万条训练）作参照。
3. 检测：验证集、测试集各分层抽 20,000 条；报告 AUROC 与 1% 误报率下检出率；阈值取验证集良性分数分位数。
4. 速度：测 TabPFN 每秒可推理的行数，按"2 种设定 × 900 次查询 × n 条攻击流"估算攻击耗时；
   超过 budget 秒则自动减少 n（不少于 10），仍超则只跑 STRICT，并在输出中注明。
5. 攻击：复用 11 脚本的 run()（判决型 500 次 + 分数型爬山 400 次），所有构造流须满足约束（违反率 0）。
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from nfv3_constraints import apply_split  # noqa: E402

_spec = importlib.util.spec_from_file_location("adaptive", HERE / "11_adaptive_search.py")
ad = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ad)


def strat_sample(df, n, seed):
    """按 Attack 列分层抽 n 条（各类至少 1 条，若该类够）。"""
    rng = np.random.default_rng(seed)
    frac = min(1.0, n / len(df))
    parts = []
    for _, g in df.groupby("Attack", sort=True):
        k = max(1, int(round(len(g) * frac)))
        parts.append(g.iloc[rng.choice(len(g), size=min(k, len(g)), replace=False)])
    out = pd.concat(parts)
    if len(out) > n:
        out = out.iloc[rng.choice(len(out), size=n, replace=False)]
    return out


def load_tabpfn(seed, fit_mode=None, device="cpu"):
    import tabpfn
    import torch
    print(f"tabpfn {getattr(tabpfn, '__version__', '?')}，torch {torch.__version__}，CUDA 可用 {torch.cuda.is_available()}", flush=True)
    from tabpfn import TabPFNClassifier
    tried = []
    try:
        from tabpfn.constants import ModelVersion
        m = TabPFNClassifier.create_default_for_version(ModelVersion.V2, device=device, random_state=seed)
        print("已用 create_default_for_version(ModelVersion.V2) 加载 TabPFN-2", flush=True)
        if fit_mode:
            m.set_params(fit_mode=fit_mode)  # fit_with_cache：缓存上下文，预测分数与默认完全一致（21 脚本已验证差 0）
            print(f"fit_mode={fit_mode}，device={device}", flush=True)
        return m, "TabPFN-2"
    except Exception as e:  # 接口随版本变化，逐个尝试并如实报告
        tried.append(f"create_default_for_version: {type(e).__name__}: {e}")
    try:
        m = TabPFNClassifier(model_path="tabpfn-v2-classifier.ckpt", device=device, random_state=seed)
        print("已用 model_path='tabpfn-v2-classifier.ckpt' 加载", flush=True)
        if fit_mode:
            m.set_params(fit_mode=fit_mode)
        return m, "TabPFN-2"
    except Exception as e:
        tried.append(f"model_path: {type(e).__name__}: {e}")
    print("无法确定加载 TabPFN-2 的方式，尝试记录如下（不改用需要登录的新版权重）：", flush=True)
    for t in tried:
        print("  -", t, flush=True)
    raise SystemExit(2)


def main(src, seed, ctx, n, budget, neval=20_000, fit_mode="fit_with_cache", device="cpu"):
    t0 = time.time()
    d = apply_split(pd.read_pickle(ad.PROC / f"{src}.pkl"), "random", seed=seed)
    allf = [c for c in d.columns if c not in ad.NON_FEAT]
    tr, va, te = d[d.split == "train"], d[d.split == "val"], d[d.split == "test"]
    C = strat_sample(tr, ctx, seed)
    V = strat_sample(va, neval, seed + 1)
    T = strat_sample(te, neval, seed + 2)
    print(f"{src} s{seed}：上下文 {len(C)} 条（攻击占比 {C.Label.mean():.3f}），验证 {len(V)}，测试 {len(T)}", flush=True)

    t1 = time.time()
    tab, tabname = load_tabpfn(seed, fit_mode, device)
    print(f"TabPFN 加载 {time.time() - t1:.1f}s", flush=True)
    t1 = time.time()
    tab.fit(C[allf].to_numpy(np.float32), C.Label.to_numpy())
    print(f"TabPFN fit {time.time() - t1:.1f}s", flush=True)

    class TabWrap:  # 统一成 DataFrame 输入的 predict_proba，分批推理
        def __init__(self, m, bs=2000):
            self.m, self.bs = m, bs

        def predict_proba(self, X):
            A = np.asarray(X, dtype=np.float32)
            return np.vstack([self.m.predict_proba(A[i:i + self.bs]) for i in range(0, len(A), self.bs)])

    rf_ctx = RandomForestClassifier(n_estimators=100, max_depth=20, n_jobs=-1, random_state=seed).fit(C[allf], C.Label)
    models = {tabname: (TabWrap(tab), allf), "RF-ctx（同等 1k 数据）": (rf_ctx, allf)}
    ref = ad.MOD / f"{src}_RAW_RF_s{seed}.joblib"
    if ref.exists():
        b = joblib.load(ref)
        models["RF-全量（TNSM 正式模型）"] = (b["model"], b["features"])

    # 推理速度
    t1 = time.time()
    _ = models[tabname][0].predict_proba(T[allf].iloc[:2000])
    thr_rows = 2000 / max(time.time() - t1, 1e-6)
    est = 2 * 900 * n / thr_rows
    print(f"TabPFN 推理 {thr_rows:.0f} 行/秒；n={n} 时攻击估计 {est / 60:.1f} 分钟", flush=True)
    n_tab, settings_tab = n, ("STRICT", "LOOSE")
    if est > budget:
        n_tab = max(10, int(budget * thr_rows / (2 * 900)))
        if 2 * 900 * n_tab / thr_rows > budget:
            settings_tab = ("STRICT",)
        print(f"  超出预算 {budget}s：TabPFN 攻击改为 n={n_tab}，设定 {settings_tab}", flush=True)

    rows = []
    te_att = T[T.Label == 1][allf]
    for name, (model, feats) in models.items():
        t1 = time.time()
        sv = model.predict_proba(V[feats])[:, 1]
        st = model.predict_proba(T[feats])[:, 1]
        ben = sv[V.Label.to_numpy() == 0]
        thrs = {f"FPR {f:.1%}": float(np.quantile(ben, 1 - f)) for f in ad.FPRS}
        thrs["默认 0.5"] = 0.5
        print(f"  [{name}] 验证+测试推理 {time.time() - t1:.0f}s", flush=True)
        auc = roc_auc_score(T.Label, st)
        tpr1 = float((st[T.Label.to_numpy() == 1] > thrs["FPR 1.0%"]).mean())
        print(f"\n[{name}] AUROC {auc:.4f}，1% 误报率下检出率 {tpr1:.3f}", flush=True)
        is_tab = name == tabname
        nn = n_tab if is_tab else n
        for setting in (settings_tab if is_tab else ("STRICT", "LOOSE")):
            rng = np.random.default_rng(seed)
            s_att = model.predict_proba(te_att[feats])[:, 1]
            # 选流：在 1%、5% 误报率与默认 0.5 三个工作点都被检出的攻击流（不再要求 0.1% 工作点，
            # 否则数据少的模型（RF-ctx）在 0.1% 下一条都检不出、无法攻击）；因此 FPR 0.1% 列仅作参考，主报 1%。
            sel_thr = max(thrs["FPR 1.0%"], thrs["FPR 5.0%"], thrs["默认 0.5"])
            det = te_att[s_att > sel_thr]
            if not len(det):
                print(f"  {setting}：无在 1%/5%/0.5 工作点均被检出的攻击流，跳过", flush=True)
                continue
            X0 = det.iloc[rng.choice(len(det), size=min(nn, len(det)), replace=False)]
            t1 = time.time()
            hard, sb, viol = ad.run(model, feats, thrs, X0, setting, rng)
            for t, thr in thrs.items():
                for cap in ad.CAPS_REPORT:
                    rows.append({"源": src, "种子": seed, "模型": name, "上下文/训练条数": len(C) if name != "RF-全量（TNSM 正式模型）" else "约30万",
                                 "AUROC": auc, "TPR@FPR1%": tpr1, "设定": setting, "工作点": t, "阈值": thr,
                                 "代价上限": f"≤{cap:g}×", "攻击流数": len(X0),
                                 "判决型成功率": hard[t][cap], "分数型成功率": sb[t][cap], "构造流违反率": viol})
            print(f"  {setting}：n={len(X0)}，FPR1% ≤1× 判决型 {hard['FPR 1.0%'][1.0]:.1%} / 分数型 {sb['FPR 1.0%'][1.0]:.1%}，"
                  f"违反率 {viol:.4%}（{time.time() - t1:.0f}s）", flush=True)
    rep = pd.DataFrame(rows)
    out = ad.RES / f"S_tabpfn_pilot_{src}_s{seed}.csv"
    rep.to_csv(out, index=False, encoding="utf-8-sig")
    if len(rep):
        v = rep[rep["代价上限"] == "≤1×"].pivot_table(index=["模型", "设定"], columns="工作点", values="分数型成功率", sort=False)
        pd.set_option("display.width", 250)
        print("\n分数型攻击成功率（代价 ≤1×）：")
        print(v.round(3).to_string())
        print(f"构造流最大违反率：{rep['构造流违反率'].max()}（必须为 0）")
    print(f"已写入 {out}，总用时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="NF-UNSW-NB15-v3", choices=ad.DATASETS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=1000)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--budget", type=int, default=1500)
    ap.add_argument("--neval", type=int, default=20_000, help="验证集、测试集各抽多少条")
    ap.add_argument("--fit-mode", default="fit_with_cache", help="TabPFN fit_mode；传 none 用库默认")
    ap.add_argument("--device", default="cpu", help="cpu 或 cuda")
    a = ap.parse_args()
    main(a.src, a.seed, a.ctx, a.n, a.budget, a.neval, None if a.fit_mode == "none" else a.fit_mode, a.device)
