"""
21_tabpfn_speed.py
TabPFN-2 在 CPU 上的推理速度测试：比较 fit_mode（默认 / fit_with_cache）与 n_estimators（8/4/1），
以及批大小（攻击时每步只查少量流，单次调用开销可能才是瓶颈）。

用法（项目根目录）：python 04_代码/21_tabpfn_speed.py [--src NF-UNSW-NB15-v3] [--seed 0] [--ctx 1000]
输出：屏幕 + 03_结果/S_tabpfn_speed_<源>.csv
每种配置报告：批 1000 条的行/秒、批 10 条的单次调用秒数、与默认配置预测分数的最大差异、在 2000 条测试样本上的 AUROC。
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from nfv3_constraints import apply_split  # noqa: E402

_spec = importlib.util.spec_from_file_location("pilot", HERE / "20_tabpfn_pilot.py")
pl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pl)
ad = pl.ad


def main(src, seed, ctx):
    import torch
    print(f"torch 线程数 {torch.get_num_threads()}", flush=True)
    d = apply_split(pd.read_pickle(ad.PROC / f"{src}.pkl"), "random", seed=seed)
    allf = [c for c in d.columns if c not in ad.NON_FEAT]
    C = pl.strat_sample(d[d.split == "train"], ctx, seed)
    T = pl.strat_sample(d[d.split == "test"], 2000, seed + 2)
    Xc, yc = C[allf].to_numpy(np.float32), C.Label.to_numpy()
    Xt, yt = T[allf].to_numpy(np.float32), T.Label.to_numpy()
    base, _ = pl.load_tabpfn(seed)
    configs = [("默认", 8), ("默认", 1), ("fit_with_cache", 8), ("fit_with_cache", 4), ("fit_with_cache", 1)]
    rows, ref = [], None
    for mode, ne in configs:
        m = pl.load_tabpfn(seed)[0]
        params = {"n_estimators": ne}
        if mode != "默认":
            params["fit_mode"] = mode
        try:
            m.set_params(**params)
            t1 = time.time()
            m.fit(Xc, yc)
            tfit = time.time() - t1
            m.predict_proba(Xt[:10])  # 预热
            t1 = time.time()
            p = m.predict_proba(Xt[:1000])[:, 1]
            rps = 1000 / (time.time() - t1)
            t1 = time.time()
            for _ in range(3):
                m.predict_proba(Xt[1000:1010])
            call10 = (time.time() - t1) / 3
            pall = np.concatenate([p, m.predict_proba(Xt[1000:])[:, 1]])
            if ref is None:
                ref = pall
            r = {"fit_mode": mode, "n_estimators": ne, "fit秒": round(tfit, 1), "批1000行每秒": round(rps, 1),
                 "批10单次秒": round(call10, 2), "AUROC": round(roc_auc_score(yt, pall), 4),
                 "与默认8最大分数差": round(float(np.abs(pall - ref).max()), 4), "错误": ""}
        except Exception as e:
            r = {"fit_mode": mode, "n_estimators": ne, "错误": f"{type(e).__name__}: {e}"}
        print(r, flush=True)
        rows.append(r)
    out = ad.RES / f"S_tabpfn_speed_{src}.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"已写入 {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="NF-UNSW-NB15-v3", choices=ad.DATASETS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=1000)
    a = ap.parse_args()
    main(a.src, a.seed, a.ctx)
