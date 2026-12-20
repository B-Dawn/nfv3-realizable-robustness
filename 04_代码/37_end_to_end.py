"""
37_end_to_end.py
端到端验证：投影算子 P 的预测，与"在数据包层面真实执行动作 → 由流导出器重新导出"的结果是否一致？
攻击者据 P 找到的绕过，在真实导出后是否仍然绕过？

流程（每个数据集、模型、设定；种子 s；1% FPR；代价 ≤1×）：
  1. 与 11 脚本相同地抽取 200 条被检出的测试攻击流 x（只保留 TCP/UDP、总包数 ≤ 3000）。
  2. 生成器 g：由 x 生成一条数据包级会话（scapy 写 pcap），再用 NFStream + 插件导出为 NF v3 记录 B（"基准流"）。
     生成器只匹配计数、字节、时长、TTL、标志、窗口；包大小均分、时间均匀，因此 B 与 x 不完全相同（报告保真度）。
  3. 在 B 上运行与正文相同预算的分数型攻击（500 次随机 + 20 轮 × 20 变异，代价 ≤1×），预测由 P 给出；
     每条流保留分数最低的动作 a，"预测绕过" = score(P(B, a)) ≤ 阈值。
  4. 在数据包层面执行 a（追加包、延时、TTL、窗口、标志；规则见 realize()），导出得到 R；
     比较 P(B, a) 与 R 的逐特征一致性，以及 score(R) ≤ 阈值的"实际绕过"。
导出器字段定义（nProbe 风格，NetFlow v3 未完全公开，部分为推断）：
  IN/OUT 包数与 IP 层字节；时长（ms）；最长/最短包（双向）；包长分段计数（双向）；客户端/服务器标志按位或；
  窗口最大值；正反向包间隔 min/max/avg/stddev（NFStream，ms）；吞吐量 = 字节 × 8000 / 流时长（时长 0 时按 1 ms，
  与数据一致）；MIN/MAX_TTL：UNSW 取双向，CIC/ToN 取客户端（依据见 03_结果 中 TTL 方向检验）。
  SECOND_BYTES 的定义无法从数据推断，重传、L7、ICMP/DNS/FTP 攻击者不可改：这些字段取自记录 / 按 P 缩放，不参与验证。
用法：python 04_代码/37_end_to_end.py <源> --seed 0 [--n 200]
输出：03_结果/Z_e2e_<源>_s<seed>.csv（绕过一致性）、Z_e2e_feat_<源>_s<seed>.csv（逐特征一致性）、Z_e2e_fid_<源>_s<seed>.csv（生成器保真度）
"""
import argparse
import importlib.util
import os
import sys
import tempfile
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
from nfv3_projection import BINS, HDR_OTHER, HDR_TCP, MTU  # noqa: E402

from nfstream import NFPlugin, NFStreamer  # noqa: E402
from scapy.all import IP, TCP, UDP, Raw, wrpcap  # noqa: E402

ROOT = HERE.parent
PROC, RES, MOD = ROOT / "01_数据" / "processed", ROOT / "03_结果", ROOT / "05_模型"
NON_FEAT = {"Label", "Attack", "split", "FLOW_START_MILLISECONDS"}
Q_RAND, ROUNDS, LAM, CAP = 500, 20, 20, 1.0
MAXPK = 3000
COPY = ["L7_PROTO", "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS", "RETRANSMITTED_OUT_BYTES", "RETRANSMITTED_OUT_PKTS",
        "ICMP_TYPE", "ICMP_IPV4_TYPE", "DNS_QUERY_TYPE", "DNS_TTL_ANSWER", "FTP_COMMAND_RET_CODE"]
NOT_VALIDATED = COPY + ["SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES"]
SYN_FIN_RST = 0x07


# ---------------------------------------------------------------- 生成器 g 与动作执行
def gen_packets(r, bidir_ttl):
    """记录 → 包列表 [时间ms, 方向(0客户端/1服务器), IP长度, TTL, 标志, 窗口]。"""
    tcp = int(round(r.PROTOCOL)) == 6
    hdr = HDR_TCP if tcp else HDR_OTHER
    nc, ns = int(r.IN_PKTS), int(r.OUT_PKTS)

    def even(n, total, lo, hi):
        if n == 0:
            return []
        base = np.full(n, total // n, dtype=float)
        base[: int(total - base.sum())] += 1
        return list(np.clip(base, lo, hi))

    L, S = float(r.LONGEST_FLOW_PKT), float(r.SHORTEST_FLOW_PKT)
    L = min(max(L, hdr), MTU); S = min(max(S, hdr), L)

    def place(n, total, forced):
        """把 forced 中的大小放入该方向，其余均分；可行则返回列表，否则 None。"""
        if len(forced) > n:
            return None
        rest = n - len(forced)
        rem = total - sum(forced)
        if rest == 0:
            return list(forced) if abs(rem) < 1 else None
        avg = rem / rest
        if avg < S - 1e-9 or avg > L + 1e-9:
            return None
        return list(forced) + even(rest, rem, S, L)

    plan = None
    for fc, fs in (([S], [L]), ([L], [S]), ([S, L], []), ([], [S, L]), ([S], []), ([L], []), ([], [S]), ([], [L])):
        a, b = place(nc, r.IN_BYTES, fc), place(ns, r.OUT_BYTES, fs)
        if a is not None and b is not None:
            plan = (a, b)
            break
    if plan is None:
        plan = (even(nc, r.IN_BYTES, hdr, MTU), even(ns, r.OUT_BYTES, hdr, MTU))
    sz_c, sz_s = plan

    def flags(n, bitmap):
        bitmap = int(bitmap) if tcp else 0
        mid = bitmap & ~SYN_FIN_RST & 0xFF
        f = [mid] * n
        if n:
            f[0] |= bitmap & 0x02
            f[-1] |= bitmap & 0x05
            if n == 1:
                f[0] = bitmap
        return f

    def times(n, dur, gmin, gmax):
        if n <= 1:
            return np.zeros(n)
        g = np.full(n - 1, dur / (n - 1))
        if n >= 4 and gmax > gmin >= 0:
            mid = (dur - gmin - gmax) / (n - 3)
            if gmin <= mid <= gmax:
                g = np.concatenate([[gmin, gmax], np.full(n - 3, mid)])
        return np.concatenate([[0], np.cumsum(g)])

    tc = times(nc, r.DURATION_IN, r.SRC_TO_DST_IAT_MIN, r.SRC_TO_DST_IAT_MAX)
    s0 = max(0.0, r.FLOW_DURATION_MILLISECONDS - r.DURATION_OUT)
    ts = s0 + times(ns, r.DURATION_OUT, r.DST_TO_SRC_IAT_MIN, r.DST_TO_SRC_IAT_MAX)
    ts = np.maximum(ts, 0.001)  # 首包总是客户端
    if bidir_ttl and ns > 0:
        ttl_c, ttl_s = [r.MIN_TTL] * nc, r.MAX_TTL
    else:
        ttl_c, ttl_s = [r.MIN_TTL] + [r.MAX_TTL] * (nc - 1), 64
    wc = min(int(r.TCP_WIN_MAX_IN), 65535)
    wsv = min(int(r.TCP_WIN_MAX_OUT), 65535)
    pk = [[tc[i], 0, sz, ttl_c[i], fl, wc] for i, (sz, fl) in enumerate(zip(sz_c, flags(nc, r.CLIENT_TCP_FLAGS)))]
    pk += [[ts[i], 1, sz, ttl_s, fl, wsv] for i, (sz, fl) in enumerate(zip(sz_s, flags(ns, r.SERVER_TCP_FLAGS)))]
    return sorted(pk, key=lambda p: (p[0], p[1]))


def realize(pk, act, tcp, setting):
    """在包列表上执行动作；返回新包列表与"无法精确实现"的标记。"""
    pk = [list(p) for p in pk]
    cli = [p for p in pk if p[1] == 0]
    unreal = False
    # A2 延时：客户端各包间隔按比例拉长（与 P 的假设一致）；服务器包保持相对其前一个客户端包的时间差（因果）
    dt = float(np.round(max(0.0, act["dt"])))
    if dt > 0:
        t0, t1 = cli[0][0], cli[-1][0]
        shift, last = 0.0, 0.0
        for p in pk:  # pk 已按时间排序
            if p[1] == 0:
                new = t0 + (p[0] - t0) * (t1 - t0 + dt) / (t1 - t0) if t1 > t0 else (p[0] + dt if p is cli[-1] else p[0])
                shift = new - p[0]
                p[0] = new
            else:
                p[0] += shift
    # A1 追加包：大小与 P 相同（s_lo / s_hi 拆分），时间均匀分布在客户端首末包之间
    dp = int(np.round(max(0.0, act["dp"])))
    hdr = HDR_TCP if tcp else HDR_OTHER
    if dp > 0:
        db = float(np.clip(np.round(dp * act["size"]), dp * hdr, dp * MTU))
        s_lo, s_hi = np.floor(db / dp), np.ceil(db / dp)
        n_hi = int(db - s_lo * dp)
        t0, t1 = cli[0][0], cli[-1][0]
        mid = cli[len(cli) // 2]
        fl = (mid[4] & ~SYN_FIN_RST & 0xFF) if tcp else 0
        for k in range(dp):
            t = t0 + (t1 - t0) * (k + 1) / (dp + 1)
            pk.append([t, 0, s_hi if k < n_hi else s_lo, max(c[3] for c in cli), fl, mid[5]])
        pk.sort(key=lambda p: (p[0], p[1]))
    cli = [p for p in pk if p[1] == 0]
    if setting == "LOOSE":
        if "ttl_min" in act:
            a, b = int(np.clip(np.round(act["ttl_min"]), 1, 255)), int(np.clip(np.round(act["ttl_max"]), 1, 255))
            orig = sorted({c[3] for c in cli})
            if (min(a, b), max(a, b)) != (orig[0], orig[-1]):
                lo, hi = min(a, b), max(a, b)
                for i, c in enumerate(cli):
                    c[3] = lo if i == 0 else hi
                if len(cli) == 1 and lo != hi:
                    unreal = True
        if tcp and "win_in" in act:
            w = int(np.round(act["win_in"]))
            if w > 65535:
                unreal = True
            if w != max(c[5] for c in cli):
                for c in cli:
                    c[5] = min(w, 65535)
        if tcp and "flags_add" in act:
            cli[-1][4] |= int(np.clip(np.round(act["flags_add"]), 0, 255))
    return pk, unreal


# ---------------------------------------------------------------- pcap 与导出器
def write_pcap(flows, path):
    """flows: {fid: (proto, 包列表)}；每条流用不同的客户端地址，流之间间隔 1 小时。"""
    out = []
    for fid, (proto, pk) in flows.items():
        c = f"10.{(fid >> 16) & 255}.{(fid >> 8) & 255}.{fid & 255}"
        s = "192.168.0.1"
        base = 1_000_000.0 + fid * 3600.0
        for t, d, size, ttl, fl, win in pk:
            src, dst = (c, s) if d == 0 else (s, c)
            sp, dpt = (40000, 80) if d == 0 else (80, 40000)
            if proto == 6:
                l4 = TCP(sport=sp, dport=dpt, flags=int(fl), window=int(win))
                pay = int(size) - HDR_TCP
            else:
                l4 = UDP(sport=sp, dport=dpt)
                pay = int(size) - HDR_OTHER
            p = IP(src=src, dst=dst, ttl=int(ttl)) / l4 / Raw(b"\x00" * max(pay, 0))
            p.time = base + t / 1000.0
            out.append(p)
    wrpcap(str(path), out)


class NFv3(NFPlugin):
    def on_init(self, packet, flow):
        u = flow.udps
        u.cf = u.sf = 0
        u.ttl_c = []
        u.ttl_s = []
        u.win_c = u.win_s = 0
        u.bins = [0, 0, 0, 0, 0]
        self.on_update(packet, flow)

    def on_update(self, packet, flow):
        u, b = flow.udps, packet.ip_packet
        ihl = (b[0] & 0x0F) * 4
        ttl = b[8]
        tcp = b[9] == 6
        fl = b[ihl + 13] if tcp and len(b) > ihl + 13 else 0
        win = int.from_bytes(b[ihl + 14: ihl + 16], "big") if tcp and len(b) > ihl + 15 else 0
        if packet.direction == 0:
            u.cf |= fl
            u.ttl_c.append(ttl)
            u.win_c = max(u.win_c, win)
        else:
            u.sf |= fl
            u.ttl_s.append(ttl)
            u.win_s = max(u.win_s, win)
        s = packet.ip_size
        u.bins[0 if s <= 128 else 1 if s <= 256 else 2 if s <= 512 else 3 if s <= 1024 else 4] += 1


def export(path, bidir_ttl):
    rows = {}
    for f in NFStreamer(str(path), accounting_mode=1, idle_timeout=10 ** 7, active_timeout=10 ** 7, udps=[NFv3()],
                        n_dissections=0, statistical_analysis=True):
        parts = f.src_ip.split(".")
        fid = (int(parts[1]) << 16) | (int(parts[2]) << 8) | int(parts[3])
        u = f.udps
        ttls = u.ttl_c + (u.ttl_s if bidir_ttl else [])
        D = f.bidirectional_duration_ms
        r = {"PROTOCOL": f.protocol, "IN_BYTES": f.src2dst_bytes, "IN_PKTS": f.src2dst_packets,
             "OUT_BYTES": f.dst2src_bytes, "OUT_PKTS": f.dst2src_packets,
             "TCP_FLAGS": u.cf | u.sf, "CLIENT_TCP_FLAGS": u.cf, "SERVER_TCP_FLAGS": u.sf,
             "FLOW_DURATION_MILLISECONDS": D, "DURATION_IN": f.src2dst_duration_ms, "DURATION_OUT": f.dst2src_duration_ms,
             "MIN_TTL": min(ttls), "MAX_TTL": max(ttls),
             "LONGEST_FLOW_PKT": f.bidirectional_max_ps, "SHORTEST_FLOW_PKT": f.bidirectional_min_ps,
             "MIN_IP_PKT_LEN": f.bidirectional_min_ps, "MAX_IP_PKT_LEN": f.bidirectional_max_ps,
             "SRC_TO_DST_AVG_THROUGHPUT": f.src2dst_bytes * 8000.0 / max(D, 1),
             "DST_TO_SRC_AVG_THROUGHPUT": f.dst2src_bytes * 8000.0 / max(D, 1),
             "TCP_WIN_MAX_IN": u.win_c, "TCP_WIN_MAX_OUT": u.win_s,
             "SRC_TO_DST_IAT_MIN": f.src2dst_min_piat_ms if f.src2dst_packets > 1 else 0,
             "SRC_TO_DST_IAT_MAX": f.src2dst_max_piat_ms if f.src2dst_packets > 1 else 0,
             "SRC_TO_DST_IAT_AVG": f.src2dst_mean_piat_ms if f.src2dst_packets > 1 else 0,
             "SRC_TO_DST_IAT_STDDEV": f.src2dst_stddev_piat_ms if f.src2dst_packets > 2 else 0,
             "DST_TO_SRC_IAT_MIN": f.dst2src_min_piat_ms if f.dst2src_packets > 1 else 0,
             "DST_TO_SRC_IAT_MAX": f.dst2src_max_piat_ms if f.dst2src_packets > 1 else 0,
             "DST_TO_SRC_IAT_AVG": f.dst2src_mean_piat_ms if f.dst2src_packets > 1 else 0,
             "DST_TO_SRC_IAT_STDDEV": f.dst2src_stddev_piat_ms if f.dst2src_packets > 2 else 0}
        for (col, _, _), v in zip(BINS, u.bins):
            r[col] = v
        if fid in rows:  # 同一流被拆成两条导出记录：标记
            rows[fid]["_split"] = 1
            continue
        r["_split"] = 0
        rows[fid] = r
    return pd.DataFrame.from_dict(rows, orient="index")


def finish(E, src_rec, scaled=None):
    """补齐导出器不计算的字段：攻击者不可改的取自原记录；SECOND_BYTES 取自 scaled（P 的值）或原记录。"""
    E = E.copy()
    for c in COPY:
        E[c] = src_rec[c].to_numpy()
    sb = scaled if scaled is not None else src_rec
    for c in ("SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES"):
        E[c] = sb[c].to_numpy()
    # MIN_IP_PKT_LEN = 0 是数据中的缺失伪迹；P 保留它，导出记录同样保留
    E["MIN_IP_PKT_LEN"] = np.where(src_rec["MIN_IP_PKT_LEN"].to_numpy() == 0, 0, E["MIN_IP_PKT_LEN"])
    return E


# ---------------------------------------------------------------- 攻击（记录最佳动作）
def best_actions(model, feats, X0, setting, rng):
    n = len(X0)
    rep = X0.loc[X0.index.repeat(Q_RAND)].reset_index(drop=True)
    act = ad.sample_actions(rep, rng, setting, CAP)
    s = model.predict_proba(ad.build(rep, act, setting)[feats])[:, 1]
    c = ad.cost(rep, act)
    s = np.where(c <= CAP + 1e-12, s, np.inf).reshape(n, Q_RAND)
    j = s.argmin(axis=1)
    pick = np.arange(n) * Q_RAND + j
    cur = {k: v[pick] for k, v in act.items()}
    cur_s = s[np.arange(n), j]
    for _ in range(ROUNDS):
        rep2 = X0.loc[X0.index.repeat(LAM)].reset_index(drop=True)
        m = ad.mutate({k: np.repeat(v, LAM) for k, v in cur.items()}, rep2, rng, setting, cap=CAP)
        s2 = model.predict_proba(ad.build(rep2, m, setting)[feats])[:, 1]
        s2 = np.where(ad.cost(rep2, m) <= CAP + 1e-12, s2, np.inf).reshape(n, LAM)
        jj = s2.argmin(axis=1)
        better = s2[np.arange(n), jj] < cur_s
        sel = np.arange(n) * LAM + jj
        for k in cur:
            cur[k] = np.where(better, m[k][sel], cur[k])
        cur_s = np.where(better, s2[np.arange(n), jj], cur_s)
    return cur, cur_s


def agree(P, R, cols):
    out = {}
    for c in cols:
        p, r = P[c].to_numpy(float), R[c].to_numpy(float)
        tol = np.maximum(1.0, 1e-3 * np.abs(r))
        rel = np.abs(p - r) / np.maximum(np.abs(r), 1.0)
        out[c] = (float((np.abs(p - r) <= tol).mean()), float(np.median(rel)), float(np.quantile(rel, 0.9)))
    return out


def main(src, seed, n):
    t0 = time.time()
    bidir = src == "NF-UNSW-NB15-v3"
    os.environ["NFV3_BIDIR_TTL"] = "1" if bidir else "0"
    d = apply_split(pd.read_pickle(PROC / f"{src}.pkl"), "random", seed=seed)
    allf = [c for c in d.columns if c not in NON_FEAT]
    te = d[(d.split == "test") & (d.Label == 1)][allf]
    va = d[d.split == "val"]
    tmp = Path(tempfile.mkdtemp())
    rows, frows, fid_rows = [], [], []
    for mname in ("MLP", "RF", "XGB"):
        b = joblib.load(MOD / f"{src}_RAW_{mname}_s{seed}.joblib")
        model, feats = b["model"], b["features"]
        ben = model.predict_proba(va[feats])[:, 1][va.Label.to_numpy() == 0]
        thr = float(np.quantile(ben, 0.99))
        thr_hi = float(np.quantile(ben, 0.999))
        s_te = model.predict_proba(te[feats])[:, 1]
        det = te[s_te > max(thr_hi, 0.5)]
        det = det[det.PROTOCOL.round().isin([6, 17]) & (det.IN_PKTS >= 1) & (det.IN_PKTS + det.OUT_PKTS <= MAXPK)]
        rng = np.random.default_rng(seed)
        X = det.iloc[rng.choice(len(det), size=min(n, len(det)), replace=False)].reset_index(drop=True)
        # 2. 生成基准流并导出
        flows = {i: (int(round(r.PROTOCOL)), gen_packets(r, bidir)) for i, r in enumerate(X.itertuples())}
        write_pcap(flows, tmp / "base.pcap")
        E = export(tmp / "base.pcap", bidir).sort_index()
        keep = E.index[E._split == 0]
        X, E = X.loc[keep].reset_index(drop=True), E.loc[keep].reset_index(drop=True)
        B = finish(E, X)[allf].astype(float)
        sB = model.predict_proba(B[feats])[:, 1]
        fid = agree(B, X.astype(float), [c for c in allf if c not in NOT_VALIDATED])
        for c, (ex, med, q9) in fid.items():
            fid_rows.append({"源": src, "种子": seed, "模型": mname, "特征": c, "一致比例": ex, "相对误差中位数": med})
        detB = sB > thr
        Bd = B[detB].reset_index(drop=True)
        for setting in ("STRICT", "LOOSE"):
            rng = np.random.default_rng(1000 + seed)
            act, s_pred = best_actions(model, feats, Bd, setting, rng)
            Pv = ad.build(Bd, act, setting)
            pred = model.predict_proba(Pv[feats])[:, 1]
            # 4. 在包层面执行
            flows, unreal = {}, np.zeros(len(Bd), bool)
            base_pk = {i: gen_packets(r, bidir) for i, r in enumerate(X[detB].reset_index(drop=True).itertuples())}
            for i in range(len(Bd)):
                a_i = {k: float(v[i]) for k, v in act.items()}
                pk, u = realize(base_pk[i], a_i, int(round(Bd.PROTOCOL[i])) == 6, setting)
                flows[i], unreal[i] = (int(round(Bd.PROTOCOL[i])), pk), u
            write_pcap(flows, tmp / "real.pcap")
            ER = export(tmp / "real.pcap", bidir).sort_index()
            ok = ER.index[ER._split == 0].to_numpy()
            R = finish(ER.loc[ok].reset_index(drop=True), Bd.loc[ok].reset_index(drop=True),
                       scaled=Pv.loc[ok].reset_index(drop=True))[allf].astype(float)
            Pk = Pv.loc[ok].reset_index(drop=True)
            sR = model.predict_proba(R[feats])[:, 1]
            pe, re_ = pred[ok] <= thr, sR <= thr
            vio = int(np.any(list(check(R).values()), axis=0).sum())
            rows.append({"源": src, "种子": seed, "模型": mname, "设定": setting, "阈值": thr,
                         "原始流数": len(X), "基准仍被检出": int(detB.sum()), "比较流数": len(ok),
                         "预测绕过率": float(pe.mean()), "实际绕过率": float(re_.mean()),
                         "预测绕过且实际绕过": int((pe & re_).sum()), "预测绕过未实际绕过": int((pe & ~re_).sum()),
                         "预测未绕过但实际绕过": int((~pe & re_).sum()),
                         "无法精确实现": int(unreal[ok].sum()), "导出流违反约束": vio})
            for c, (ex, med, q9) in agree(Pk, R, [c for c in allf if c not in NOT_VALIDATED]).items():
                frows.append({"源": src, "种子": seed, "模型": mname, "设定": setting, "特征": c,
                              "一致比例": ex, "相对误差中位数": med, "相对误差90分位": q9})
            print(f"{src} s{seed} {mname} {setting}: 基准检出 {detB.sum()}/{len(X)}，预测绕过 {pe.mean():.3f}，"
                  f"实际绕过 {re_.mean():.3f}，预测→未实现 {(pe & ~re_).sum()}，未预测→实现 {(~pe & re_).sum()}，"
                  f"违反 {vio}（{time.time() - t0:.0f}s）", flush=True)
    tag = f"{src}_s{seed}"
    pd.DataFrame(rows).to_csv(RES / f"Z_e2e_{tag}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(frows).to_csv(RES / f"Z_e2e_feat_{tag}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fid_rows).to_csv(RES / f"Z_e2e_fid_{tag}.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    main(a.src, a.seed, a.n)
