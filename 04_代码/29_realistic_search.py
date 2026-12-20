"""
29_realistic_search.py
收紧动作空间的重跑（回应独立审稿 C3）。在 11 脚本的自适应搜索之上新增两个设定：
  STRICT_R：STRICT（追加包/字节、延长时长）+ 服务器 ACK（每两个追加 TCP 段一个 ACK，延迟确认，ratio=0.5）
            + DoS/DDoS 类攻击不允许放慢（dt=0），因为放慢会改变拒绝服务攻击的效果。
  LOOSE_R ：STRICT_R 再加上收紧后的发送方字段：
            - 初始 TTL 只能取常见系统默认值 {32,64,128,255} 减去该流原有跳数（跳数 = 不小于原 TTL 的最小默认值 − 原 TTL），
              且结果 ≥ 1；只在原流 MIN_TTL == MAX_TTL 时修改（两者相同才说明 TTL 只来自客户端），MIN=MAX=新值；
            - 客户端标志位只允许追加 PSH(0x08) 与 URG(0x20)，不再允许 FIN/RST/SYN 等会改变连接状态的位；
            - TCP 接收窗口仍可在 [0, 65535] 内设置（可由套接字选项控制）。
其余（查询预算、爬山、阈值、样本抽取、随机种子）与 11 脚本正式模式完全一致，因此与 L_formal 结果可逐项对照。

用法（项目根目录）：python 04_代码/29_realistic_search.py <源> --seed s [--variant RAW|noTTL] [--n 200]
输出：03_结果/R_real_<源>_<variant>_s<seed>.csv（列同 L_formal，另加"设定"取 STRICT_R / LOOSE_R）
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

_spec = importlib.util.spec_from_file_location("adaptive", HERE / "11_adaptive_search.py")
ad = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ad)
_spec2 = importlib.util.spec_from_file_location("ackmod", HERE / "18_ack_sensitivity.py")
ack = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(ack)   # 注意：该模块导入时会替换 ad 中的 build；下面我们显式使用原始 build
_build_base = ack._build_orig

ACK_RATIO = 0.5
DEFAULTS = np.array([32, 64, 128, 255])
FLAG_OK = (0x08, 0x20)  # PSH, URG
DOS_COL = "_dos"
_orig_sample, _orig_mutate = ad.sample_actions, ad.mutate


def _base(setting):
    return "LOOSE" if setting == "LOOSE_R" else "STRICT"


def _ttl_options(X):
    t = np.round(X.MIN_TTL.to_numpy(float)).astype(int)
    d0 = np.array([DEFAULTS[DEFAULTS >= v].min() if v <= 255 else 255 for v in t])
    hops = d0 - t
    opts = DEFAULTS[None, :] - hops[:, None]
    opts = np.where(opts >= 1, opts, -1)
    return opts, (X.MIN_TTL.to_numpy() == X.MAX_TTL.to_numpy())


def _realize(act, X, rng):
    """把 LOOSE 动作投到收紧后的空间（就地）。"""
    n = len(X)
    opts, same = _ttl_options(X)
    # 选择与当前 TTL 动作最接近的合法默认值（保持爬山的连续性），并以 0.3 概率随机换一个合法默认值
    cur = act["ttl_min"].astype(float)
    dist = np.abs(opts - cur[:, None]) + np.where(opts < 1, 1e9, 0)
    j = dist.argmin(axis=1)
    jr = np.array([rng.choice(np.flatnonzero(o >= 1)) for o in opts])
    j = np.where(rng.random(n) < 0.3, jr, j)
    newt = opts[np.arange(n), j].astype(float)
    keep = ~same | (act["ttl_min"] == X.MIN_TTL.to_numpy())
    act["ttl_min"] = np.where(keep, X.MIN_TTL.to_numpy(float), newt)
    act["ttl_max"] = np.where(keep, X.MAX_TTL.to_numpy(float), newt)
    f = act["flags_add"].astype(np.int64)
    act["flags_add"] = (f & (FLAG_OK[0] | FLAG_OK[1])).astype(float)
    return act


def _no_delay_for_dos(act, X):
    if DOS_COL in X.columns:
        act["dt"] = np.where(X[DOS_COL].to_numpy() > 0, 0.0, act["dt"])
    return act


def sample_actions(X, rng, setting, cap):
    act = _orig_sample(X, rng, _base(setting), cap)
    if setting == "LOOSE_R":
        act = _realize(act, X, rng)
    return _no_delay_for_dos(act, X)


def mutate(act, X, rng, setting, cap=10.0):
    m = _orig_mutate(act, X, rng, _base(setting), cap)
    if setting == "LOOSE_R":
        m = _realize(m, X, rng)
    return _no_delay_for_dos(m, X)


def build(X, act, setting):
    Y = _build_base(X.drop(columns=[DOS_COL], errors="ignore"), act, _base(setting))
    return ack.add_acks(X.drop(columns=[DOS_COL], errors="ignore"), Y, act, ACK_RATIO)


ad.sample_actions, ad.mutate, ad.build = sample_actions, mutate, build


def is_dos(attack: pd.Series) -> np.ndarray:
    a = attack.astype(str).str.lower()
    return (a.str.contains("dos") | a.str.contains("ddos")).to_numpy().astype(float)


def main(src, n, seed, variant, suffix=""):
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
        for setting in ("STRICT_R", "LOOSE_R"):
            rng = np.random.default_rng(seed)           # 与 11 脚本相同的抽样
            s_te = model.predict_proba(te[feats])[:, 1]
            det = te[s_te > max(thrs.values())]
            X0 = det.iloc[rng.choice(len(det), size=min(n, len(det)), replace=False)] if len(det) else det
            if not len(X0):
                continue
            X0 = X0.copy()
            X0[DOS_COL] = is_dos(te_full.loc[X0.index, "Attack"])
            t1 = time.time()
            hard, sb, viol = ad.run(model, feats, thrs, X0, setting, rng)
            for t, thr in thrs.items():
                for cap in ad.CAPS_REPORT:
                    rows.append({"源": src, "变体": variant, "种子": seed, "模型": mname, "设定": setting,
                                 "工作点": t, "阈值": thr, "代价上限": f"≤{cap:g}×", "样本数": len(X0),
                                 "DoS占比": float(X0[DOS_COL].mean()),
                                 "判决型成功率": hard[t][cap], "分数型成功率": sb[t][cap], "构造流违反率": viol})
            print(f"  {src} {variant} s{seed} {mname} {setting}: FPR1% ≤1× 判决型 {hard['FPR 1.0%'][1.0]:.3f} / "
                  f"分数型 {sb['FPR 1.0%'][1.0]:.3f}，违反率 {viol:.4%}（{time.time() - t1:.0f}s）", flush=True)
    rep = pd.DataFrame(rows)
    out = ad.RES / f"R_real{suffix}_{src}_{variant}_s{seed}.csv"
    rep.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"构造流最大违反率：{rep['构造流违反率'].max()}（必须为 0）；已写入 {out}，用时 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", choices=ad.DATASETS)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variant", default="RAW", choices=["RAW", "noTTL"])
    ap.add_argument("--ack", type=float, default=0.5, help="服务器 ACK 比例；0 = 只保留 DoS 不放慢等其余限制（用于分解）")
    a = ap.parse_args()
    ACK_RATIO = a.ack
    main(a.src, a.n, a.seed, a.variant, "" if a.ack == 0.5 else f"_ack{a.ack:g}")
