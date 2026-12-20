import pandas as pd,glob,re,sys
R='03_结果/'; TEX=sys.argv[1]
s=open(TEX,encoding='utf-8').read()
ST={'STRICT':r'\textsc{Strict}','LOOSE':r'\textsc{Loose}'}
def replace_rows(label,rows):
    global s
    m=re.search(r'\\label\{'+re.escape(label)+r'\}.*?\\bottomrule',s,re.S); blk=m.group(0)
    lines=blk.split('\n'); old=[l for l in lines if l.startswith('UNSW &')]
    assert len(old)==len(rows),(label,len(old),len(rows))
    it=iter(rows); new='\n'.join(next(it) if l.startswith('UNSW &') else l for l in lines)
    s=s.replace(blk,new)
# defenses
N=pd.concat([pd.read_csv(f,encoding='utf-8-sig') for f in glob.glob(R+'N_at_NF-UNSW-NB15-v3_s?.csv')])
D=['D0 不防御','D1 无约束增强','D1′ 无约束对抗训练','D2 约束内随机增强','D3 约束内对抗训练']
a=N.groupby(['模型','防御'])['AUROC'].mean().unstack()[D]
replace_rows('tab:s-def-auc',[f"UNSW & {m} & "+' & '.join(f'{v:.3f}' for v in a.loc[m])+r'\\' for m in ['RF','XGB','MLP']])
N=N[N['代价上限']=='≤1×']
for i,op in enumerate(['FPR 0.1%','FPR 1.0%','FPR 5.0%','默认 0.5']):
    g=N[N['工作点']==op].groupby(['模型','设定','防御'])['分数型成功率'].mean().unstack()[D]
    replace_rows(f'tab:s-def-{i}',[f"UNSW & {m} & {ST[st]} & "+' & '.join(f'{v:.3f}' for v in g.loc[(m,st)])+r'\\' for m in ['RF','XGB','MLP'] for st in ['STRICT','LOOSE']])
# ack (seeds 0-2)
L=pd.concat([pd.read_csv(f,encoding='utf-8-sig') for f in glob.glob(R+'L_formal_NF-UNSW-NB15-v3_RAW_s[012].csv')])
k=lambda d:d[(d['代价上限']=='≤1×')&(d['工作点']=='FPR 1.0%')].groupby(['模型','设定'])['分数型成功率'].mean()
q5=k(pd.concat([pd.read_csv(f,encoding='utf-8-sig') for f in glob.glob(R+'Q_ack_NF-UNSW-NB15-v3_r0.5_s?.csv')]))
q1=k(pd.concat([pd.read_csv(f,encoding='utf-8-sig') for f in glob.glob(R+'Q_ack_NF-UNSW-NB15-v3_r1_s?.csv')])); l0=k(L)
replace_rows('tab:s-ack',[f"UNSW & {m} & {ST[st]} & {l0[(m,st)]:.3f} & {q5[(m,st)]:.3f} & {q1[(m,st)]:.3f}"+r'\\' for m in ['RF','XGB','MLP'] for st in ['STRICT','LOOSE']])
if len(sys.argv)>2 and sys.argv[2]=='methods':
    P=pd.concat([pd.read_csv(f) for f in glob.glob(R+'P_methods_NF-UNSW-NB15-v3_s?.csv')])
    A=P[P['方式'].str.startswith('(A)')]; B=P[P['方式'].str.startswith('(B)')]
    rows=[]
    for m in ['RF','XGB','MLP']:
        for st in ['STRICT','LOOSE']:
            a=A[(A['模型']==m)&(A['设定']==st)]; b=B[(B['模型']==m)&(B['设定']==st)]
            lo=b[b['代价上限'].astype(str).str.contains('低')]['约束内成功率'].mean(); hi=b[b['代价上限'].astype(str).str.contains('高')]['约束内成功率'].mean()
            rep=a['约束内成功率'].mean(); viol=a['成功样本违反率'].mean()
            vs='--' if rep==0 else f'{viol:.3f}'
            rows.append(f"UNSW & {m} & {ST[st]} & {a['无约束成功率'].mean():.3f} & {rep:.3f} & {vs} & {lo:.3f} & {hi:.3f}"+r'\\')
    replace_rows('tab:s-methods',rows)
open(TEX,'w',encoding='utf-8').write(s)
print('ok')
