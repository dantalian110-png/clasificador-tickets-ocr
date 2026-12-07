from pathlib import Path
from collections import Counter,defaultdict
import re
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import f1_score

from dataset_paths import get_sroie_root
ROOT=get_sroie_root()/'train'
BASE=Path(__file__).resolve().parent.parent
df=pd.read_csv(BASE/'outputs'/'sroie_train_lines_v1.csv')
df=df.loc[~df.ignored].copy().reset_index(drop=True)
df['key']=df.text.fillna('').astype(str).str.strip().str.upper()
X=df.text.fillna('').astype(str); y=df.label; groups=df.company_group
labels=['company','date','address','total','otro']; no_total=['company','date','address','otro']
folds=list(GroupKFold(n_splits=5).split(X,y,groups))
vectorizers=[('word',TfidfVectorizer()),('char_wb',TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5)))]
models=[('LogisticRegression',LogisticRegression(max_iter=1000)),('LinearSVC',LinearSVC(C=1.0,max_iter=5000)),('ComplementNB',ComplementNB())]
score_store={}; oof={}
for vname,vec in vectorizers:
 for mname,clf in models:
  fold_scores=[]; pred_all=np.empty(len(df),dtype=object)
  for fold,(tr,va) in enumerate(folds,1):
   pipe=Pipeline([('tfidf',clone(vec)),('clf',clone(clf))]);pipe.fit(X.iloc[tr],y.iloc[tr]);p=pipe.predict(X.iloc[va]);pred_all[va]=p;truth=y.iloc[va]
   fs={c:f1_score(truth,p,labels=[c],average='macro',zero_division=0) for c in labels}
   fs['macro']=f1_score(truth,p,labels=labels,average='macro',zero_division=0)
   fs['macro4']=f1_score(truth,p,labels=no_total,average='macro',zero_division=0)
   fold_scores.append(fs)
  score_store[(vname,mname)]=fold_scores;oof[(vname,mname)]=pred_all
  print('SUMMARY',vname,mname,{k:f'{np.mean([s[k] for s in fold_scores]):.4f}±{np.std([s[k] for s in fold_scores],ddof=1):.4f}' for k in fold_scores[0]})

# Fold-level difference and validation composition for the two LinearSVC variants.
a=score_store[('word','LinearSVC')];b=score_store[('char_wb','LinearSVC')]
print('FOLD_PAIR_DIFF_CHAR_MINUS_WORD',[round(b[i]['macro']-a[i]['macro'],4) for i in range(5)])
print('CHAR_WINS',sum(b[i]['macro']>a[i]['macro'] for i in range(5)),'OF',len(folds))
for k,(tr,va) in enumerate(folds,1):
 z=df.iloc[va]
 print('FOLD_INFO',k,'tickets',z.ticket_id.nunique(),'groups',z.company_group.nunique(),'lines',len(z),'company_lines',int((z.label=='company').sum()),'class_support',z.label.value_counts().to_dict())

# Majority lookup by normalized text learned only on each fold's train partition.
for fold,(tr,va) in enumerate(folds,1):
 hist=defaultdict(Counter)
 for key,label in zip(df.iloc[tr].key,df.iloc[tr].label):hist[key][label]+=1
 fallback=Counter(df.iloc[tr].label).most_common(1)[0][0]
 pred=[hist[key].most_common(1)[0][0] if key in hist else fallback for key in df.iloc[va].key]
 val=df.iloc[va]; totalmask=val.label.eq('total').to_numpy(); rec=sum((np.array(pred)=='total')&totalmask)/max(1,totalmask.sum())
 print('MEMO_FOLD',fold,'train_seen_texts',len(hist),'val_total',int(totalmask.sum()),'total_recall',round(float(rec),4),'lookup_acc',round(float(np.mean(np.array(pred)==val.label.to_numpy())),4))

# Balanced char SVC.
bal_scores=[];bal_pred=np.empty(len(df),dtype=object)
for fold,(tr,va) in enumerate(folds,1):
 pipe=Pipeline([('tfidf',TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5))),('clf',LinearSVC(C=1.0,max_iter=5000,class_weight='balanced'))])
 pipe.fit(X.iloc[tr],y.iloc[tr]);p=pipe.predict(X.iloc[va]);bal_pred[va]=p;truth=y.iloc[va]
 bal_scores.append({c:f1_score(truth,p,labels=[c],average='macro',zero_division=0) for c in labels}|{'macro':f1_score(truth,p,labels=labels,average='macro',zero_division=0),'macro4':f1_score(truth,p,labels=no_total,average='macro',zero_division=0)})
print('BALANCED_CHAR_SUMMARY',{k:f'{np.mean([s[k] for s in bal_scores]):.4f}±{np.std([s[k] for s in bal_scores],ddof=1):.4f}' for k in bal_scores[0]})

# False negatives for company from best unweighted table model: char_wb + LinearSVC.
pred=oof[('char_wb','LinearSVC')];fn=df.index[(df.label=='company')&(pred!='company')].tolist()
print('COMPANY_FN_COUNT',len(fn),'support',int((df.label=='company').sum()),'mean_len',round(float(df.loc[fn,'key'].str.len().mean()),2),'median_len',float(df.loc[fn,'key'].str.len().median()),'len_le8',round(float((df.loc[fn,'key'].str.len()<=8).mean()),3),'pred_as',Counter(pred[fn]))
rng=np.random.default_rng(2026);sample=sorted(rng.choice(fn,size=min(15,len(fn)),replace=False).tolist())
for ix in sample:
 r=df.loc[ix]; box=(ROOT/'box'/f'{r.ticket_id}.txt').read_text(encoding='utf8').splitlines();raw=box[int(r.line_index)];nums=list(map(int,raw.split(',',8)[:8]));yf=min(nums[1::2])/max(1,max(int(v) for q in box for v in q.split(',',8)[:8][1::2]))
 print('COMPANY_FN',r.ticket_id,int(r.line_index)+1,repr(r.text),'chars',len(r.key),'yfrac',round(yf,3),'pred',pred[ix])
