import pandas as pd,glob,sys,numpy as np
M=sys.argv[1]; op=sys.argv[2] if len(sys.argv)>2 else 'FPR 1.0%'
fs=[f for f in glob.glob(f'{M}/03_结果/T_pool_attack_*_sp?.csv') if '_init_' not in f]
d=pd.concat([pd.read_csv(f,encoding='utf-8-sig') for f in fs])
d=d[(d['代价上限']=='≤1×')&(d['工作点']==op)&(d['攻击种子']==0)]
S={'NF-UNSW-NB15-v3':'UNSW','NF-CSE-CIC-IDS2018-v3':'CIC','NF-ToN-IoT-v3':'ToN'}
rows=[]
for (src,var,m,st,sp),g in d.groupby(['源','变体','模型','设定','切分']):
    ev=g[g['半区']=='eval'].set_index('目标')['分数型成功率']; se=g[g['半区']=='sel'].set_index('目标')['分数型成功率']
    rs=[f'r{i}' for i in range(10)]; e=ev[rs]; s=se[rs]
    rows.append(dict(data=S[src]+('' if var=='RAW' else ' (no TTL)'),model=m,setting=st,split=sp,med=e.median(),lo=e.min(),hi=e.max(),rng=e.max()-e.min(),
                     mean=e.mean(),pick=e[s.idxmin()],ens3=ev.get('ENS3',np.nan),ens10=ev.get('ENS10',np.nan)))
r=pd.DataFrame(rows)
t=r.groupby(['data','model','setting']).agg(med=('med','mean'),lo=('lo','mean'),hi=('hi','mean'),maxrange=('rng','max'),rnd=('mean','mean'),pick=('pick','mean'),ens3=('ens3','mean'),ens10=('ens10','mean')).reset_index()
r.to_csv(f'rq4_splits_{M}_{op[-4:-1]}.csv',index=False)
t.to_csv(f'rq4_all_{M}_{op[-4:-1]}.csv',index=False)
v=t[t.maxrange>=0.05] if len(sys.argv)<4 else t
pd.set_option('display.width',200); print(v.round(3).to_string(index=False))
