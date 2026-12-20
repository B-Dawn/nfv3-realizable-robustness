import pandas as pd,glob,sys,numpy as np
M=sys.argv[1]; R=f'{M}/03_结果/'
S={'NF-UNSW-NB15-v3':'UNSW','NF-CSE-CIC-IDS2018-v3':'CIC','NF-ToN-IoT-v3':'ToN'}
A=pd.concat([pd.read_csv(f,encoding='utf-8-sig') for f in glob.glob(R+'T_pool_attack_*.csv')])
A=A[A['代价上限']=='≤1×']; A['key']=A['源'].map(S)+'/'+A['变体']+'/'+A['模型']+'/'+A['设定']
rs=[f'r{i}' for i in range(10)]
def evtab(init,op,half='eval',aseed=0):
    d=A[(A['仅初始化']==init)&(A['工作点']==op)&(A['半区']==half)&(A['攻击种子']==aseed)&(A['目标'].isin(rs))]
    return d.pivot_table(index=['key','切分'],columns='目标',values='分数型成功率')[rs]
out={}
for op in ['FPR 1.0%','FPR 0.1%']:
    e=evtab(False,op); rng=e.max(axis=1)-e.min(axis=1)
    out[f'F6 configs any split range>=0.3 @{op}']=f"{(rng.groupby('key').max()>=0.3).sum()} of {rng.groupby('key').ngroups}"
    strict=((e<=0.05).any(axis=1)&(e>=0.5).any(axis=1)); out[f'F6 stricter criterion cases @{op}']=f'{strict.sum()} of {len(strict)}'
    lohi=e.min(axis=1).groupby('key').mean(), e.max(axis=1).groupby('key').mean()
    out[f'max within-split range @{op}']=f'{rng.max():.3f} ({rng.idxmax()})'
e=evtab(False,'FPR 1.0%'); out['UNSW XGB LOOSE min/max avg']=f"{e.min(axis=1).loc['UNSW/RAW/XGB/LOOSE'].mean():.3f} / {e.max(axis=1).loc['UNSW/RAW/XGB/LOOSE'].mean():.3f}"
out['noTTL MLP LOOSE min/max avg']=f"{e.min(axis=1).loc['UNSW/noTTL/MLP/LOOSE'].mean():.3f} / {e.max(axis=1).loc['UNSW/noTTL/MLP/LOOSE'].mean():.3f}"
# variance
V=pd.read_csv(R+'T_pool_variance.csv'); V=V[~V['仅初始化']]
for op in ['FPR 1.0%','FPR 0.1%']:
    v=V[V['工作点']==op].copy(); tot=v[['切分间方差','重训间方差','攻击随机方差']].sum(axis=1); v=v[tot>0.001]; t=tot[tot>0.001]
    sh=v['重训间方差']/t; sp=v['切分间方差']/t; at=v['攻击随机方差']/t
    out[f'F6 var>0.001 configs @{op}']=len(v)
    out[f'F6 retrain share range @{op}']=f'{sh.min():.2f}-{sh.max():.2f}; retrain>0.5 in {(sh>0.5).sum()}'
    out[f'F6 attack share max/median @{op}']=f'{at.max():.2f}/{at.median():.2f}'
    if (sh<=0.5).any(): out[f'F6 exceptions @{op}']=str(list(zip(v['源'][sh<=0.5].map(S),v['模型'][sh<=0.5],v['设定'][sh<=0.5],sp[sh<=0.5].round(2))))
# attack reps
d=A[(~A['仅初始化'])&(A['目标'].isin(['r0']))&(A['半区']=='eval')&(A['工作点'].isin(['FPR 1.0%','FPR 0.1%']))]
g=d.groupby(['key','切分','工作点'])['分数型成功率'].agg(lambda x:x.max()-x.min()); out['attack-seed max change r0']=f'{g.max():.3f}'
# init-only ratio
rat=[]
for op in ['FPR 1.0%','FPR 0.1%']:
    full=evtab(False,op); ini=evtab(True,op)
    fr=(full.max(axis=1)-full.min(axis=1)); ir=(ini.max(axis=1)-ini.min(axis=1))
    for k in ir.index:
        if k[0].split('/')[2] in ('MLP','RF') and k in fr.index and fr[k]>=0.05: rat.append(ir[k]/fr[k])
rat=np.array(rat); out['init ratio n/median/min/max']=f'{len(rat)} / {np.median(rat):.2f} / {rat.min():.2f} / {rat.max():.2f}'
# selection
e=evtab(False,'FPR 1.0%'); s=evtab(False,'FPR 1.0%','sel')
pick=pd.Series([e.loc[i,s.loc[i].idxmin()] for i in e.index],index=e.index); best=e.min(axis=1); mean=e.mean(axis=1)
var=(e.max(axis=1)-e.min(axis=1)).groupby('key').mean()
var=var[(e.max(axis=1)-e.min(axis=1)).groupby('key').max()>=0.1].index
pk=(pick-best).groupby('key').mean()
out['F7 pick-best avg over variable']=f'{pk.loc[var].mean():.3f}; configs >0.005: {list(pk.loc[var][pk.loc[var]>0.005].round(3).items())}'
gain=(mean-pick).groupby('key').mean(); out['F7 max gain (mean-pick)']=f'{gain.max():.3f} {gain.idxmax()}'
# detection of selected vs median
D=pd.concat([pd.read_csv(f,encoding='utf-8-sig') for f in glob.glob(R+'T_pool_detect_*.csv') if '_init_' not in f])
D['key']=D['源'].map(S)+'/'+D['变体']+'/'+D['模型']
dd,da=[],[]
for (k,sp),r in pick.items() if False else []: pass
for idx in e.index:
    k,sp=idx; kk='/'.join(k.split('/')[:3]); sel=s.loc[idx].idxmin()
    x=D[(D.key==kk)&(D['切分']==sp)].set_index('目标')
    if not len(x): continue
    if k in var:
        dd.append(x.loc[sel,'TPR|FPR 1.0%']-x.loc[rs,'TPR|FPR 1.0%'].median()); da.append(x.loc[sel,'AUROC']-x.loc[rs,'AUROC'].median())
out['F7 selected TPR - median TPR range']=f'{min(dd):+.3f}..{max(dd):+.3f}; AUROC diff min {min(da):+.4f}'
# averaging
E=pd.read_csv(R+'T_pool_ensemble.csv'); E=E[(~E['仅初始化'])&(E['工作点']=='FPR 1.0%')]; E['key']=E['源'].map(S)+'/'+E['变体']+'/'+E['模型']+'/'+E['设定']
eg=E.groupby('key')[['ENS10','单模型中位数','TPR变化@1%_ENS10']].mean()
ev=eg.loc[var]; out['F8 avg10 < median']=f"{(ev.ENS10<ev['单模型中位数']).sum()} of {len(ev)}; TPR chg {E[E.key.isin(var)]['TPR变化@1%_ENS10'].min():+.3f}..{E[E.key.isin(var)]['TPR变化@1%_ENS10'].max():+.3f}"
pm=pick.groupby('key').mean().loc[var]; diff=ev.ENS10-pm
out['F8 avg10 vs selected better/worse/tie(<0.005?)']=f'{(diff<-0.005).sum()}/{(diff>0.005).sum()}/{(diff.abs()<=0.005).sum()}  diffs {diff.round(3).to_dict()}'
for k,v in out.items(): print(f'{k}: {v}')
