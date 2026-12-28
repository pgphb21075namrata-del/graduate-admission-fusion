import pandas as pd,numpy as np
from scipy import stats
r=pd.read_csv('results_by_split.csv');A=r.pivot(index='split',columns='model',values='Acc');n=len(A)
print(A.agg(['mean','std','min','max']).T.round(2))
def t(a,b):
    """Nadeau-Bengio corrected resampled t-test"""
    x=A[a]-A[b];se=np.sqrt((1/n+99/401)*x.var(ddof=1));q=stats.t.ppf(.975,n-1);return round(x.mean(),2),(round(x.mean()-q*se,2),round(x.mean()+q*se,2)),round(2*stats.t.sf(abs(x.mean()/se),n-1),3),'wins/ties/loss',(x>0).sum(),(x==0).sum(),(x<0).sum()
for p in(('Stacking','LR'),('CFI-N','LR'),('CFI-U','LR'),('Stacking','KNN'),('Stacking','NB'),('Stacking','DT'),('CFI-N','KNN'),('CFI-N','NB'),('CFI-N','DT'),('CFI-U','KNN'),('CFI-U','NB'),('CFI-U','DT'),('CFI-N','CFI-U'),('CFI-N','Stacking'),('CFI-N','Average'),('LR','KNN'),('LR','DT')):print(p,t(*p))
print('best model per split',A.drop(columns='Average').idxmax(axis=1).value_counts().to_dict())
e=pd.read_csv('errors_near_threshold.csv');g=e.groupby('model')[['near_err','far_err','near_n']].sum();g['near_rate']=g.near_err/g.near_n*100;g['far_rate']=g.far_err/(99*n-g.near_n)*100;g['share_near']=g.near_err/(g.near_err+g.far_err)*100;print(g.round(1))
print(pd.read_csv('fusion_details.csv').describe().round(3).to_string())
