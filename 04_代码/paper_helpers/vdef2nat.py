import pandas as pd,sys
src,dst=sys.argv[1],sys.argv[2]
NM={'D0':'D0 不防御','D1':'D1 无约束增强','D1b':'D1′ 无约束对抗训练','D2':'D2 约束内随机增强','D3':'D3 约束内对抗训练'}
v=pd.read_csv(src,encoding='utf-8-sig'); v=v[v['防御'].isin(NM)&v['设定'].isin(['STRICT','LOOSE'])].copy(); v['防御']=v['防御'].map(NM)
v.to_csv(dst,index=False,encoding='utf-8-sig')
