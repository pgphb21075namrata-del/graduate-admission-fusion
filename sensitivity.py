import experiment as E,numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from joblib import Parallel,delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
def run(s,th,base,k=5,dep=4):
    y=(E.chance>=th-1e-9).astype(int);a,b=train_test_split(np.arange(500),test_size=99,stratify=y,random_state=s)
    M=E.models(s);M['KNN']=E.sc(KNeighborsClassifier(k));M['DT']=E.sc(DecisionTreeClassifier(max_depth=dep,random_state=s));cv=StratifiedKFold(5,shuffle=True,random_state=s)
    O=np.column_stack([cross_val_predict(M[m],E.X[a],y[a],cv=cv,method='predict_proba')[:,1] for m in base])
    T=np.column_stack([M[m].fit(E.X[a],y[a]).predict_proba(E.X[b])[:,1] for m in base]);v=((O>=.5)==y[a][:,None]).mean(0)
    f=lambda h:(h==y[b]).mean()*100
    o={m:f(T[:,i]>=.5) for i,m in enumerate(base)};o['LR']=f(M['LR'].fit(E.X[a],y[a]).predict(E.X[b]))
    o['Stacking']=f(LogisticRegression().fit(O,y[a]).predict(T));o['CFI-N']=f(E.choquet(T,v/v.sum())>=.5);o['CFI-U']=f(E.choquet(T,v)>=E.choquet(1-T,v));return o
B=('KNN','NB','DT')
for n,a in {'th .70':(.70,B),'th .80':(.80,B),'k15 depth3':(.75,B,15,3),'with LR, NB, KNN':(.75,('LR','NB','KNN'))}.items():
    r=pd.DataFrame(Parallel(2)(delayed(run)(s,*a) for s in range(200)));print(n,r.mean().round(2).to_dict())
