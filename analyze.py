"""Run in this folder. Source and assumptions in README.md."""
import pandas as pd,numpy as np,json
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,average_precision_score,confusion_matrix
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
d=pd.read_csv('hr.csv')
assert d.EmployeeNumber.is_unique and not d.isna().any().any() and not d.duplicated().any()
y=d.Attrition.eq('Yes').astype(int)
num='JobSatisfaction EnvironmentSatisfaction JobInvolvement WorkLifeBalance JobLevel MonthlyIncome YearsAtCompany YearsSinceLastPromotion YearsInCurrentRole YearsWithCurrManager TrainingTimesLastYear'.split()
cat=['OverTime','BusinessTravel','JobRole']
X=d[num+cat]
p={'Always stay':np.zeros(len(d))+.0,'Logistic regression':np.zeros(len(d)),'Random forest':np.zeros(len(d))}
imp=[]
for tr,te in StratifiedKFold(5,shuffle=True,random_state=42).split(X,y):
 for name,model in zip(list(p)[1:],[LogisticRegression(max_iter=2000),RandomForestClassifier(n_estimators=300,min_samples_leaf=3,random_state=42)]):
  pipe=make_pipeline(ColumnTransformer([('scale',StandardScaler(),num),('cat',OneHotEncoder(handle_unknown='ignore'),cat)]),model)
  pipe.fit(X.iloc[tr],y.iloc[tr])
  p[name][te]=pipe.predict_proba(X.iloc[te])[:,1]
  if name=='Logistic regression':
   imp.append(permutation_importance(pipe,X.iloc[te],y.iloc[te],scoring='roc_auc',n_repeats=5,random_state=42).importances_mean)
rows=[]
for name,s in p.items():
 for t in [.2,.3,.4,.5]:
  pred=s>=t
  rows.append([name,t,accuracy_score(y,pred),precision_score(y,pred,zero_division=0),recall_score(y,pred),f1_score(y,pred),roc_auc_score(y,s),average_precision_score(y,s),*confusion_matrix(y,pred).ravel()])
m=pd.DataFrame(rows,columns='Model Threshold Accuracy Precision Recall F1 AUC AP TN FP FN TP'.split()).round(5)
print(m.to_string(index=False));m.to_csv('metrics.csv',index=False)
a=pd.Series(np.mean(imp,axis=0),index=X.columns).sort_values(ascending=False)
print(a.head());a.to_csv('importance.csv',header=['Mean AUC decrease'])
g=d.groupby(['Department','OverTime','WorkLifeBalance']).Attrition.agg(n='size',left=lambda v:v.eq('Yes').sum()).reset_index()
g.to_csv('groups.csv',index=False)
c=X[num].assign(OverTime=d.OverTime.eq('Yes').astype(int),Attrition=y).corr()
fig,ax=plt.subplots(figsize=(13,10));im=ax.imshow(c,cmap='RdBu_r',vmin=-1,vmax=1)
for i in range(len(c)):
 for j in range(len(c)):ax.text(j,i,f'{c.iloc[i,j]:.2f}',ha='center',va='center',color='white' if abs(c.iloc[i,j])>.55 else '#122d40',fontsize=9)
ax.set_xticks(range(len(c)),c.columns,rotation=50,ha='right');ax.set_yticks(range(len(c)),c.columns)
ax.set_title('Pearson correlations  |  IBM fictional HR data  •  1,470 records',pad=20)
fig.colorbar(im,shrink=.7);fig.tight_layout();fig.savefig('Correlations.png',dpi=150)
data=[g.to_dict('records'),m.to_dict('records'),a.round(4).to_dict()]
open('Attrition.html','w').write(open('template.html').read().replace('DATA_HERE',json.dumps(data)))
