"""33_aggregate_revision.py：汇总修订实验（10 种子攻击表、收紧动作空间、迭代 PGD、RQ3 留出、RQ4 对照）。"""
import glob, numpy as np, pandas as pd
from pathlib import Path
RES = Path(__file__).resolve().parent.parent / "03_结果"
S = {'NF-UNSW-NB15-v3': 'UNSW', 'NF-CSE-CIC-IDS2018-v3': 'CIC', 'NF-ToN-IoT-v3': 'ToN'}
def agg(files, key):
    d = pd.concat([pd.read_csv(f) for f in files])
    g = d[d['代价上限'] == '≤1×'].groupby(['源', '变体', '模型', '设定', '工作点'])['分数型成功率']
    o = g.agg(['mean', 'std', 'count']).reset_index(); o['来源'] = key; return o
L = agg(glob.glob(str(RES / 'L_formal_*_s?.csv')), 'orig')
R = agg(glob.glob(str(RES / 'R_real_*_s?.csv')), 'real')
A = pd.concat([L, R]); A['源'] = A['源'].map(S)
A.to_csv(RES / 'W_attack_10seeds.csv', index=False, encoding='utf-8-sig')
print(A.groupby(['来源', '源', '变体'])['count'].min().to_string())
for op in ['FPR 1.0%', 'FPR 0.1%']:
    x = A[A['工作点'] == op].copy(); x['v'] = x['mean'].round(3).astype(str) + '±' + x['std'].round(3).astype(str)
    print('\n', op); print(x.pivot_table(index=['源', '变体', '模型'], columns=['来源', '设定'], values='v', aggfunc='first').to_string())
