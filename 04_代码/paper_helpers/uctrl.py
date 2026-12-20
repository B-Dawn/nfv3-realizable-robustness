import pandas as pd,glob,sys
M=sys.argv[1]; R=f'{M}/03_结果/'; S={'NF-UNSW-NB15-v3':'UNSW','NF-CSE-CIC-IDS2018-v3':'CIC','NF-ToN-IoT-v3':'ToN'}
T=pd.concat([pd.read_csv(f,encoding='utf-8-sig') for f in glob.glob(R+'T_pool_attack_*_sp0.csv') if '_init_' not in f])
T=T[(T['代价上限']=='≤1×')&(T['工作点']=='FPR 1.0%')&(T['攻击种子']==0)]
U=pd.concat([pd.read_csv(f,encoding='utf-8-sig') for f in glob.glob(R+'U_ctrl_NF*_sp0.csv')])
U=U[(U['代价上限']=='≤1×')&(U['工作点']=='FPR 1.0%')]
rs=[f'r{i}' for i in range(10)]; rows=[]
for (src,var,m,st),g in T.groupby(['源','变体','模型','设定']):
    ev=g[g['半区']=='eval'].set_index('目标')['分数型成功率']; se=g[g['半区']=='sel'].set_index('目标')['分数型成功率']
    sel=se[rs].idxmin()
    u=U[(U['源']==src)&(U['变体']==var)&(U['模型']==m)]
    uo=u[u['设定']==st].set_index('目标')['分数型成功率']
    ur=u[u['设定']==st+'_R'].set_index('目标')['分数型成功率']
    rows.append(dict(src=S[src],var=var,model=m,set=st,orig_mean=ev[rs].mean(),orig_sel=ev[sel],ens10=ev['ENS10'],cap=uo.get('CAP'),
        R_mean=ur[rs].mean(),R_sel=ur[sel],R_min=ur[rs].min(),R_max=ur[rs].max(),R_ens10=ur['ENS10'],R_cap=ur['CAP']))
o=pd.DataFrame(rows); o.to_csv(R+'U_ctrl_summary_rebuilt.csv',index=False); print(o.round(3).to_string())
