"""Repeated evaluation for the graduate-admission paper.
Data: Kaggle "Graduate Admission 2", file Admission_Predict_Ver1.1.csv (500 rows). Usage: python experiment.py [number_of_splits]"""
import sys,warnings;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from joblib import Parallel,delayed
from scipy.optimize import brentq
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression,SGDClassifier
from sklearn.model_selection import StratifiedKFold,cross_val_predict,train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

d=pd.read_csv('Admission_Predict_Ver1.1.csv');d.columns=[c.strip() for c in d.columns]
X=d.iloc[:,1:8].values;chance=d['Chance of Admit'].values;y=(chance>=0.75).astype(int)
sc=lambda m:make_pipeline(StandardScaler(),m)

def lam(g):
    """Solve 1+L = prod(1+L*g_i) for the Sugeno lambda-measure."""
    s=sum(g)
    if abs(s-1)<1e-9:return 0.0
    f=lambda L:np.prod(1+L*np.array(g))-1-L
    return brentq(f,-1+1e-9,-1e-9) if s>1 else brentq(f,1e-9,1e6)
def choquet(P,g):
    L=lam(g);out=np.zeros(len(P))
    for r,p in enumerate(P):
        G=0.0
        for i in np.argsort(-p):
            G2=G+g[i]+L*G*g[i];out[r]+=p[i]*(G2-G);G=G2
    return out
def models(s):
    return {'LR':sc(LogisticRegression()),'SGD':sc(SGDClassifier(random_state=s)),'MLP':sc(MLPClassifier(hidden_layer_sizes=(100,),max_iter=600,random_state=s)),
            'RF':RandomForestClassifier(n_estimators=100,random_state=s),'SVM':sc(SVC(kernel='rbf')),'KNN':sc(KNeighborsClassifier(5)),'NB':sc(GaussianNB()),'DT':sc(DecisionTreeClassifier(max_depth=4,random_state=s))}
BASE=('KNN','NB','DT')
def one(s):
    a,b=train_test_split(np.arange(500),test_size=99,stratify=y,random_state=s)
    M=models(s);H={}
    for k,m in M.items():H[k]=m.fit(X[a],y[a]).predict(X[b])
    cv=StratifiedKFold(5,shuffle=True,random_state=s);fresh=models(s)
    O=np.column_stack([cross_val_predict(fresh[k],X[a],y[a],cv=cv,method='predict_proba')[:,1] for k in BASE])
    T=np.column_stack([M[k].predict_proba(X[b])[:,1] for k in BASE])
    v=((O>=.5)==y[a][:,None]).mean(0);w=v/v.sum()
    H['Stacking']=LogisticRegression().fit(O,y[a]).predict(T)
    c=choquet(T,w);assert np.allclose(c,T@w)                       # Eq. (5)
    H['CFI-N']=(c>=.5).astype(int)                                  # normalised densities
    H['CFI-U']=(choquet(T,v)>=choquet(1-T,v)).astype(int)           # validation accuracy as density
    H['Average']=(T.mean(1)>=.5).astype(int)
    R=[]
    for k,h in H.items():
        t=y[b];R.append((s,k,int((h&t).sum()),int(((1-h)&t).sum()),int((h&(1-t)).sum()),int(((1-h)&(1-t)).sum())))
    near=np.abs(chance[b]-.75)<=.0500001
    E=[(s,k,int((h!=y[b])[near].sum()),int((h!=y[b])[~near].sum()),int(near.sum())) for k,h in H.items()]
    return R,E,(s,lam(v),*v,int((H['CFI-N']!=H['Average']).sum()),int((H['CFI-N']!=H['CFI-U']).sum()))
if __name__=='__main__':
    N=int(sys.argv[1]) if len(sys.argv)>1 else 200
    Z=Parallel(2)(delayed(one)(s) for s in range(N))
    r=pd.DataFrame([x for z in Z for x in z[0]],columns=['split','model','TP','FN','FP','TN'])
    r['Acc']=(r.TP+r.TN)/99*100;r['Prec']=100*r.TP/(r.TP+r.FP);r['Rec']=100*r.TP/(r.TP+r.FN);r['F1']=200*r.TP/(2*r.TP+r.FP+r.FN)
    r['MCC']=(r.TP*r.TN-r.FP*r.FN)/np.sqrt(1.0*(r.TP+r.FP)*(r.TP+r.FN)*(r.TN+r.FP)*(r.TN+r.FN))
    r.to_csv('results_by_split.csv',index=False)
    e=pd.DataFrame([x for z in Z for x in z[1]],columns=['split','model','near_err','far_err','near_n']);e.to_csv('errors_near_threshold.csv',index=False)
    pd.DataFrame([z[2] for z in Z],columns=['split','lambda','v_KNN','v_NB','v_DT','CFI_N_vs_average','CFI_N_vs_CFI_U']).to_csv('fusion_details.csv',index=False)
    print(r.groupby('model')[['Acc','Prec','Rec','F1','MCC','FP','FN']].agg(['mean','std']).round(2).sort_values(('Acc','mean')).to_string())
