"""
25_retrain_pool.py
增量实验（重训多样性）第 1 步：在固定数据切分下重复"重训"K 次，构成模型池。

与 12 脚本的区别（拆开变异来源）：
  - 数据切分只由 --split-seed 决定，池内所有模型共用同一切分（同一验证集、同一测试集）。
  - "重训" r = 0..K-1：重新从训练集分层抽 N_TRAIN 行（抽样种子 = 10000*split + r），并以 r 作模型初始化种子。
    这模拟"用同分布的新一批数据重新训练"。注意：本项目 XGB 未开 subsample/colsample，
    只换 random_state 时 XGB 结果不变，因此重训必须包含训练样本重抽。
  - --init-only：只换初始化、不重抽训练样本（用于分解"样本 vs 初始化"两个来源；XGB 在此模式下应完全相同）。

用法（项目根目录）：
  python 04_代码/25_retrain_pool.py <源数据集名> --split-seed 0 --k 10 [--variant RAW|noTTL] [--init-only] [--quick]
输出：
  05_模型/pool/<源>_<变体>[_init]_sp<split>_<模型>_r<r>.joblib
  03_结果/T_pool_train_<源>_<变体>[_init]_sp<split>.csv（同一测试集上的 AUROC、各工作点 TPR/FPR）
已存在的模型文件跳过训练（可断点续跑），但仍重新评估。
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

_spec = importlib.util.spec_from_file_location("b04", HERE / "04_baseline_artifact.py")
b04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b04)

ROOT = HERE.parent
PROC, RES, MOD = ROOT / "01_数据" / "processed", ROOT / "03_结果", ROOT / "05_模型" / "pool"
DATASETS = ["NF-UNSW-NB15-v3", "NF-CSE-CIC-IDS2018-v3", "NF-ToN-IoT-v3"]
NON_FEAT = {"Label", "Attack", "split", "FLOW_START_MILLISECONDS"}
TTL = ["MIN_TTL", "MAX_TTL"]
FPRS = [0.001, 0.01, 0.05]


def models(seed):
    ms = b04.models()
    for m in ms.values():
        est = m.steps[-1][1] if hasattr(m, "steps") else m
        est.set_params(random_state=seed)
    return ms


def tag(src, variant, init_only, split, quick=False):
    return f"{src}_{variant}{'_init' if init_only else ''}_sp{split}{'_quick' if quick else ''}"


def main(src, split, k, variant, init_only, quick):
    t0 = time.time()
    MOD.mkdir(parents=True, exist_ok=True)
    RES.mkdir(exist_ok=True)
    n_train = 20_000 if quick else b04.N_TRAIN
    n_test = 20_000 if quick else b04.N_TEST
    d = apply_split(pd.read_pickle(PROC / f"{src}.pkl"), "random", seed=split)
    feats = [c for c in d.columns if c not in NON_FEAT and not (variant == "noTTL" and c in TTL)]
    trall = d[d.split == "train"]
    va = d[d.split == "val"]
    te = b04.cap(d[d.split == "test"], n_test, split)
    yv, yt = va.Label.to_numpy(), te.Label.to_numpy()
    T = tag(src, variant, init_only, split, quick)
    rows = []
    for r in range(k):
        samp_seed = 10000 * split + (0 if init_only else r)
        tr = b04.cap(trall, n_train, samp_seed)
        for mname, model in models(r).items():
            path = MOD / f"{T}_{mname}_r{r}.joblib"
            t1 = time.time()
            if path.exists():
                model = joblib.load(path)["model"]
                status = "已存在"
            else:
                model.fit(tr[feats], tr.Label)
                status = "新训练"
            sv = model.predict_proba(va[feats])[:, 1]
            ben = sv[yv == 0]
            thrs = {f"FPR {f:.1%}": float(np.quantile(ben, 1 - f)) for f in FPRS}
            thrs["默认 0.5"] = 0.5
            if status == "新训练":
                joblib.dump({"model": model, "features": feats, "thresholds": thrs, "split_seed": split,
                             "retrain": r, "sample_seed": samp_seed, "variant": variant,
                             "init_only": init_only}, path)
            st = model.predict_proba(te[feats])[:, 1]
            row = {"源": src, "变体": variant, "仅初始化": init_only, "切分": split, "重训": r, "模型": mname,
                   "AUROC": roc_auc_score(yt, st), "状态": status, "秒": round(time.time() - t1, 1)}
            for kk, thr in thrs.items():
                pred = st > thr
                row[f"阈值|{kk}"] = thr
                row[f"TPR|{kk}"] = float(pred[yt == 1].mean())
                row[f"FPR|{kk}"] = float(pred[yt == 0].mean())
            rows.append(row)
            print(f"  {T} {mname} r{r}: AUROC {row['AUROC']:.4f} TPR@1% {row['TPR|FPR 1.0%']:.4f}（{status} {row['秒']}s）",
                  flush=True)
    out = RES / f"T_pool_train_{T}.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"已写入 {out}，用时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", choices=DATASETS)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--variant", default="RAW", choices=["RAW", "noTTL"])
    ap.add_argument("--init-only", action="store_true")
    ap.add_argument("--quick", action="store_true", help="冒烟测试：训练/测试各抽 2 万行")
    a = ap.parse_args()
    main(a.src, a.split_seed, a.k, a.variant, a.init_only, a.quick)
