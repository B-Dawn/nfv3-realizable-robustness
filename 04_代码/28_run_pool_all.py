"""
28_run_pool_all.py
增量实验（重训多样性）总控：依次运行 25（训练模型池）→ 26（攻击）→ 27（汇总），可断点续跑。

用法（项目根目录）：python 04_代码/28_run_pool_all.py [--splits 0,1,2] [--k 10]
日志：03_结果/T_pool_run.log（每步开始/结束/耗时/返回码）；已完成的攻击结果文件存在时跳过该步。
顺序：UNSW(RAW, noTTL) → CIC(RAW) → ToN(RAW)；每个组合先跑全部切分，再额外跑切分 0 的"仅初始化"对照。
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = ROOT / "03_结果"
LOG = RES / "T_pool_run.log"
JOBS = [("NF-UNSW-NB15-v3", "RAW"), ("NF-UNSW-NB15-v3", "noTTL"),
        ("NF-CSE-CIC-IDS2018-v3", "RAW"), ("NF-ToN-IoT-v3", "RAW")]


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def step(args):
    t = time.time()
    log("开始：" + " ".join(args))
    r = subprocess.run([sys.executable, *args], cwd=ROOT)
    log(f"结束（返回码 {r.returncode}，{time.time() - t:.0f}s）：" + " ".join(args))
    if r.returncode != 0:
        raise SystemExit(f"步骤失败，已停止：{' '.join(args)}")


def main(splits, k):
    RES.mkdir(exist_ok=True)
    log(f"===== 总控开始：splits={splits} k={k} python={sys.executable} =====")
    for src, var in JOBS:
        plan = [(s, False) for s in splits] + [(splits[0], True)]
        for s, init in plan:
            extra = ["--variant", var] + (["--init-only"] if init else [])
            tag = f"{src}_{var}{'_init' if init else ''}_sp{s}"
            step(["04_代码/25_retrain_pool.py", src, "--split-seed", str(s), "--k", str(k), *extra])
            if (RES / f"T_pool_attack_{tag}.csv").exists():
                log(f"跳过攻击（已有结果）：{tag}")
            else:
                step(["04_代码/26_pool_attack.py", src, "--split-seed", str(s), "--k", str(k), *extra])
    step(["04_代码/27_aggregate_pool.py"])
    log("===== 全部完成 =====")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="0,1,2")
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args()
    main([int(x) for x in a.splits.split(",")], a.k)
