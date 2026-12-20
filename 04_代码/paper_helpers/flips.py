import pandas as pd,glob,numpy as np,sys
R=sys.argv[1]; S={'NF-UNSW-NB15-v3':'UNSW','NF-CSE-CIC-IDS2018-v3':'CIC','NF-ToN-IoT-v3':'ToN'}
L=pd.concat([pd.read_csv(f,encoding='utf-8-sig') for f in glob.glob(R+'L_formal_*_RAW_s?.csv')]); L=L[L['代价上限']=='≤1×']; L['d']=L['源'].map(S)
g=L.groupby(['d','模型','设定','工作点'])['分数型成功率'].mean(); s1=L[L['工作点']=='FPR 1.0%']
A=pd.concat([pd.read_csv(f,encoding='utf-8-sig') for f in glob.glob(R+'T_pool_attack_*_RAW_sp?.csv')])
A=A[(A['代价上限']=='≤1×')&(A['工作点']=='FPR 1.0%')&(A['攻击种子']==0)&(A['半区']=='eval')&A['目标'].isin([f'r{i}' for i in range(10)])]; A['d']=A['源'].map(S)
Rr=pd.concat([pd.read_csv(f,encoding='utf-8-sig') for f in glob.glob(R+'R_real_NF*_RAW_s?.csv')]); Rr=Rr[(Rr['代价上限']=='≤1×')&(Rr['工作点']=='FPR 1.0%')]; Rr['d']=Rr['源'].map(S)
gr=Rr.groupby(['d','模型','设定'])['分数型成功率'].mean()
P=pd.concat([pd.read_csv(f) for f in glob.glob(R+'P_methods_*_s?.csv')]); P['d']=P['源'].map(S)
A3=P[P['方式'].str.startswith('(A)')]; B3=P[P['方式'].str.startswith('(B)')&P['代价上限'].astype(str).str.contains('低')]
u=A3.groupby(['d','模型','设定'])['无约束成功率'].mean(); rp=A3.groupby(['d','模型','设定'])['约束内成功率'].mean(); rz=B3.groupby(['d','模型','设定'])['约束内成功率'].mean()
cfg=[(d,m,st) for d in ['UNSW','CIC','ToN'] for m in ['RF','XGB','MLP'] for st in ['STRICT','LOOSE']]
def flips(lo,hi,md=0.0):
    cat=lambda v: np.select([np.asarray(v,float)<=lo, np.asarray(v,float)>=hi],[0,2],1)
    ch=lambda vals: len(set(cat(vals)))>1 and (np.nanmax(np.asarray(vals,float))-np.nanmin(np.asarray(vals,float)))>=md
    r={'threshold':[ch([g[(d,m,st,o)] for o in ['FPR 0.1%','FPR 1.0%','FPR 5.0%','默认 0.5']]) for d,m,st in cfg],
       'retraining':[any(ch(gg['分数型成功率']) for _,gg in A[(A.d==d)&(A['模型']==m)&(A['设定']==st)].groupby('切分')) for d,m,st in cfg],
       'run':[ch(s1[(s1.d==d)&(s1['模型']==m)&(s1['设定']==st)]['分数型成功率']) for d,m,st in cfg],
       'conservative':[ch([g[(d,m,st,'FPR 1.0%')],gr[(d,m,st+'_R')]]) for d,m,st in cfg],
       'unconstrained':[ch([u[c],rz[c]]) for c in cfg],'repair':[ch([rp[c],rz[c]]) for c in cfg]}
    o=pd.DataFrame(r,index=[f'{d} {m} {st}' for d,m,st in cfg]); o['any']=o.any(axis=1); o['any_realizable']=o[['threshold','retraining','run','conservative']].any(axis=1); return o
base=flips(0.05,0.5); print(base.sum().to_dict())
for lo in [0.02,0.05,0.1]:
    for hi in [0.3,0.5,0.7]:
        x=flips(lo,hi).sum(); print(lo,hi,x.to_dict(),'maxdev',(x-base.sum()).abs().max())
for md in [0.1,0.2]:
    x=flips(0.05,0.5,md); print('mindiff',md,x.sum().to_dict())
    if md==0.1: x.to_csv('03_结果/verdict_flips_mindiff0.1.csv')
base.to_csv('03_结果/verdict_flips.csv')
