import pandas as pd,glob,sys
M=sys.argv[1]
d=pd.concat([pd.read_csv(f,encoding='utf-8-sig') for f in glob.glob(f'{M}/03_结果/V_def_NF*_s?.csv')])
d=d[(d['代价上限']=='≤1×')&(d['工作点']=='FPR 1.0%')]
g=d.groupby(['源','模型','设定','防御'])['分数型成功率'].mean().unstack('防御')
def cnt(a,b,sts,tol):
    x=g[g.index.get_level_values('设定').isin(sts)]; df=x[a]-x[b]
    return (df<-tol).sum(),((df.abs()<=tol)).sum(),(df>tol).sum()
print('counts (tol .01 / .05), STRICT+LOOSE:')
for a,b in [('D2','D1'),('D2','D1b'),('D3','D1b'),('D2','D3'),('D1b','D0')]:
    print(f'  {a} vs {b}: {cnt(a,b,["STRICT","LOOSE"],0.01)}  ({cnt(a,b,["STRICT","LOOSE"],0.05)})')
print('heldout means:')
for st in ['STRICT','LOOSE','STRICT_R','LOOSE_R']:
    x=g.xs(st,level='设定'); m=x.mean().round(3)
    print(f'  {st}: '+' '.join(f'{k}={m[k]:.3f}' for k in ['D0','D1','D1b','D2','D3','D2s','D3s']),
          ' D2s/D1',cnt('D2s','D1',[st],0.05),' D3s/D1b',cnt('D3s','D1b',[st],0.05),' D2/D1',cnt('D2','D1',[st],0.05))
a=d.groupby(['源','模型','防御'])['AUROC'].mean().unstack('防御'); print('max AUROC change vs D0', (a.sub(a['D0'],axis=0)).abs().max().max().round(4))
x=g.loc[('NF-UNSW-NB15-v3','XGB','LOOSE')]; print('UNSW XGB LOOSE D2s vs D0', round(x['D2s'],3), round(x['D0'],3))
w=g[(g['D2s']-g['D0'])>0.01]; print('D2s worse than D0:', w[['D0','D2s']].round(3).to_dict('index'))
t=g.xs('LOOSE',level='设定').loc['NF-ToN-IoT-v3'][['D0','D1','D1b','D2','D3']].min().min(); print('ToN LOOSE min over five defenses', round(t,3))
c=g.loc[('NF-CSE-CIC-IDS2018-v3','MLP','STRICT')]; print('CIC MLP STRICT D0 D1b', round(c['D0'],3), round(c['D1b'],3))
print(g.xs('LOOSE',level='设定').loc['NF-UNSW-NB15-v3'].round(3))
