"""34_fig4_10seeds.py：用 10 个种子的结果（W_attack_10seeds.csv，原 STRICT/LOOSE）重画图 4，样式同 17 脚本。"""
import numpy as np, pandas as pd, matplotlib, sys
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
R = Path(__file__).resolve().parent.parent / "03_结果"
O = Path(sys.argv[1]) if len(sys.argv) > 1 else R
plt.rcParams.update({"font.family":"serif","font.serif":["DejaVu Serif"],"font.size":8,"axes.titlesize":8,
 "axes.labelsize":8,"legend.fontsize":7,"xtick.labelsize":7,"ytick.labelsize":7,"pdf.fonttype":42,
 "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":0.6,"lines.linewidth":1.0})
C={"RF":"#0072B2","XGB":"#D55E00","MLP":"#009E73"}; M={"RF":"o","XGB":"s","MLP":"^"}
A=pd.read_csv(R/"W_attack_10seeds.csv"); A=A[(A["变体"]=="RAW")&(A["来源"]=="orig")]
wps=["FPR 0.1%","FPR 1.0%","FPR 5.0%","默认 0.5"]; wl=["0.1%","1%","5%","0.5"]
fig,ax=plt.subplots(2,3,figsize=(7.16,3.3),sharey=True,sharex=True)
for j,lab in enumerate(["UNSW","CIC","ToN"]):
  for i,st in enumerate(["STRICT","LOOSE"]):
    a=ax[i,j]
    for m in ["RF","XGB","MLP"]:
      g=A[(A["源"]==lab)&(A["设定"]==st)&(A["模型"]==m)].set_index("工作点").loc[wps]
      x=np.arange(4)+{"RF":-0.08,"XGB":0,"MLP":0.08}[m]
      a.errorbar(x,g["mean"],yerr=g["std"],color=C[m],marker=M[m],ms=3.5,capsize=2,elinewidth=0.6,label=m if (i,j)==(0,0) else None)
    a.set_title(f"{lab}, {st.lower()}"); a.set_xticks(range(4)); a.set_xticklabels(wl); a.set_ylim(-0.05,1.05)
    a.axvspan(2.5,3.5,color="0.92",zorder=0); a.grid(axis="y",lw=0.3,color="0.85")
fig.supxlabel("Operating point (target FPR on benign validation flows, or default threshold 0.5)",fontsize=8,y=0.03)
for a in ax[:,0]: a.set_ylabel("Evasion success rate")
fig.legend(loc="upper center",ncol=3,frameon=False,bbox_to_anchor=(0.5,1.02))
fig.tight_layout(rect=(0,0.04,1,0.95)); fig.savefig(O/"fig4_tradeoff.pdf"); plt.close(fig)
print("ok")
