"""
40_looseR_decomp.py
Decomposes the conservative setting LOOSE_R (script 29) into its parts, in response to an internal review.
The review asked whether the drop in UNSW evasion under LOOSE_R comes from the default TTLs or from the other
restrictions. Every variant starts from the same base: STRICT_R restrictions (server ACK ratio 0.5, no slow-down
for DoS) plus all LOOSE sender fields. Each variant then adds one LOOSE_R restriction:
  L_base   : no further restriction (LOOSE fields + ACK + no DoS slow-down)
  L_ttldef : TTL limited to OS defaults minus hop count, on all flows
  L_ttlsame: TTL may take any value, but only on flows with MIN_TTL == MAX_TTL
  L_flags  : client flags limited to PSH/URG
  L_R      : all restrictions (= LOOSE_R of script 29; must reproduce R_real)
Everything else (models, thresholds, flows, random draws, query budget) is identical to scripts 11 and 29.

Usage (repository root; set NFV3_BIDIR_TTL=1 for UNSW):
  python 04_代码/40_looseR_decomp.py <dataset> --seed s
Output: 03_结果/S_decomp_<dataset>_RAW_s<seed>.csv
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
from nfv3_constraints import apply_split  # noqa: E402

_spec = importlib.util.spec_from_file_location("real29", HERE / "29_realistic_search.py")
r29 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r29)
ad = r29.ad

COMP = {"ttl_default": True, "ttl_same_only": True, "flags": True}
VARIANTS = {
    "L_base": dict(ttl_default=False, ttl_same_only=False, flags=False),
    "L_ttldef": dict(ttl_default=True, ttl_same_only=False, flags=False),
    "L_ttlsame": dict(ttl_default=False, ttl_same_only=True, flags=False),
    "L_flags": dict(ttl_default=False, ttl_same_only=False, flags=True),
    "L_R": dict(ttl_default=True, ttl_same_only=True, flags=True),
}


def _realize(act, X, rng):
    n = len(X)
    opts, same = r29._ttl_options(X)
    # keep the exact random-number sequence of script 29 regardless of the variant
    cur = act["ttl_min"].astype(float)
    dist = np.abs(opts - cur[:, None]) + np.where(opts < 1, 1e9, 0)
    j = dist.argmin(axis=1)
    jr = np.array([rng.choice(np.flatnonzero(o >= 1)) for o in opts])
    j = np.where(rng.random(n) < 0.3, jr, j)
    newt = opts[np.arange(n), j].astype(float) if COMP["ttl_default"] else act["ttl_min"].astype(float)
    newmax = newt if COMP["ttl_default"] else act["ttl_max"].astype(float)
    if COMP["ttl_same_only"]:
        keep = ~same | (act["ttl_min"] == X.MIN_TTL.to_numpy())
    else:
        keep = act["ttl_min"] == X.MIN_TTL.to_numpy() if COMP["ttl_default"] else np.zeros(n, bool)
    act["ttl_min"] = np.where(keep, X.MIN_TTL.to_numpy(float), newt)
    act["ttl_max"] = np.where(keep, X.MAX_TTL.to_numpy(float), newmax)
    if COMP["flags"]:
        f = act["flags_add"].astype(np.int64)
        act["flags_add"] = (f & (r29.FLAG_OK[0] | r29.FLAG_OK[1])).astype(float)
    return act


r29._realize = _realize


def main(src, n, seed, variant="RAW"):
    t0 = time.time()
    d = apply_split(pd.read_pickle(ad.PROC / f"{src}.pkl"), "random", seed=seed)
    allf = [c for c in d.columns if c not in ad.NON_FEAT]
    te_full = d[(d.split == "test") & (d.Label == 1)]
    te = te_full[allf]
    va = d[d.split == "val"]
    rows = []
    for mname in ("MLP", "RF", "XGB"):
        b = joblib.load(ad.MOD / f"{src}_{variant}_{mname}_s{seed}.joblib")
        model, feats = b["model"], b["features"]
        ben = model.predict_proba(va[feats])[:, 1][va.Label.to_numpy() == 0]
        thrs = {f"FPR {f:.1%}": float(np.quantile(ben, 1 - f)) for f in ad.FPRS}
        thrs["默认 0.5"] = 0.5
        for vname, comp in VARIANTS.items():
            COMP.update(comp)
            rng = np.random.default_rng(seed)
            s_te = model.predict_proba(te[feats])[:, 1]
            det = te[s_te > max(thrs.values())]
            X0 = det.iloc[rng.choice(len(det), size=min(n, len(det)), replace=False)].copy()
            X0[r29.DOS_COL] = r29.is_dos(te_full.loc[X0.index, "Attack"])
            same = float((X0.MIN_TTL == X0.MAX_TTL).mean())
            hard, sb, viol = ad.run(model, feats, thrs, X0, "LOOSE_R", rng)
            for t, thr in thrs.items():
                for cap in ad.CAPS_REPORT:
                    rows.append({"源": src, "变体": variant, "种子": seed, "模型": mname, "分解": vname,
                                 "工作点": t, "代价上限": f"≤{cap:g}×", "样本数": len(X0), "MIN=MAX占比": same,
                                 "判决型成功率": hard[t][cap], "分数型成功率": sb[t][cap], "构造流违反率": viol})
            print(f"  {src} s{seed} {mname} {vname}: FPR1% ≤1× 分数型 {sb['FPR 1.0%'][1.0]:.3f} 违反率 {viol:.4%}", flush=True)
    rep = pd.DataFrame(rows)
    out = ad.RES / f"S_decomp_{src}_{variant}_s{seed}.csv"
    rep.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"max violation {rep['构造流违反率'].max()} (must be 0); wrote {out}; {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", choices=ad.DATASETS)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.src, a.n, a.seed)
