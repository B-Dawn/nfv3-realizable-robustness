"""17_figures.py：由 03_结果 中的汇总 CSV 生成论文图 3–5（矢量 PDF）。"""
import glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
from pathlib import Path
# 用法（项目根目录）：python 04_代码/17_figures.py [结果目录] [输出目录]
_ROOT = Path(__file__).resolve().parent.parent
R = (sys.argv[1] if len(sys.argv) > 1 else str(_ROOT / "03_结果")).rstrip("/\\") + "/"
O = (sys.argv[2] if len(sys.argv) > 2 else str(_ROOT / "06_写作" / "figs")).rstrip("/\\") + "/"
Path(O).mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family":"serif","font.serif":["DejaVu Serif"],"font.size":8,"axes.titlesize":8,
 "axes.labelsize":8,"legend.fontsize":7,"xtick.labelsize":7,"ytick.labelsize":7,"pdf.fonttype":42,
 "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":0.6,"lines.linewidth":1.0})
C={"RF":"#0072B2","XGB":"#D55E00","MLP":"#009E73"}; M={"RF":"o","XGB":"s","MLP":"^"}
DS={"NF-UNSW-NB15-v3":"UNSW","NF-CSE-CIC-IDS2018-v3":"CIC","NF-ToN-IoT-v3":"ToN"}
# ---------- Fig.4 trade-off ----------
# ---------- Fig.5 defense heatmap ----------
N=pd.concat([pd.read_csv(f,encoding="utf-8-sig") for f in glob.glob(R+"N_at_*_s?.csv")]); N=N[(N["代价上限"]=="≤1×")&(N["工作点"]=="FPR 1.0%")]
T=N.groupby(["源","模型","防御","设定"],as_index=False)["分数型成功率"].mean().rename(columns={"分数型成功率":"分数型均值"})
dfs=["D0 不防御","D1 无约束增强","D1′ 无约束对抗训练","D2 约束内随机增强","D3 约束内对抗训练"]; dl=["D0","D1","D1′","D2","D3"]
piv=T.pivot_table(index=["源","模型","设定"],columns="防御",values="分数型均值")[dfs]
order=[(d,m,s) for d in DS for m in ["RF","XGB","MLP"] for s in ["STRICT","LOOSE"]]
piv=piv.loc[order]
fig,a=plt.subplots(figsize=(3.5,4.4))
im=a.imshow(piv.values,cmap="Greys",vmin=0,vmax=1,aspect="auto")
for (r,c),v in np.ndenumerate(piv.values):
  a.text(c,r,f"{v:.2f}",ha="center",va="center",fontsize=6.5,color="white" if v>0.55 else "black")
a.set_xticks(range(5)); a.set_xticklabels(dl,fontsize=7.5); a.xaxis.tick_top()
a.set_yticks(range(len(order))); a.set_yticklabels([f"{DS[d]} {m} {s.lower()}" for d,m,s in order],fontsize=6.5)
for y in (5.5,11.5): a.axhline(y,color="#D55E00",lw=2.2)
for s in a.spines.values(): s.set_visible(False)
cb=fig.colorbar(im,ax=a,fraction=0.04,pad=0.02); cb.set_label("Evasion success rate (lower is better)",fontsize=7); cb.ax.tick_params(labelsize=6.5)
fig.tight_layout(); fig.savefig(O+"fig5_defenses.pdf"); plt.close(fig)
