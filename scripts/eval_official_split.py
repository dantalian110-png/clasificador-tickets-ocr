import json,re
from pathlib import Path
from difflib import SequenceMatcher
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report,f1_score
from audit_v1 import label_ticket, norm
from dataset_paths import get_sroie_root
BASE=Path(__file__).resolve().parent.parent
root=get_sroie_root()
train=pd.read_csv(BASE/'outputs'/'sroie_train_lines_v1.csv');train=train.loc[~train.ignored].copy()
train_keys=sorted({norm(json.loads(p.read_text(encoding='utf8')).get('company','')) for p in (root/'train'/'entities').glob('*.txt')})
def is_shared(k):
 for t in train_keys:
  if min(len(k),len(t))/max(1,max(len(k),len(t)))<.81:continue
  if SequenceMatcher(None,k,t).ratio()>=.9:return True
 return False
def read_box(path):
 out=[];blank=0;bad=[]
 for n,raw in enumerate(path.read_bytes().splitlines(),1):
  if not raw.strip():blank+=1;continue
  try:s=raw.decode('utf-8')
  except UnicodeDecodeError:s=raw.decode('utf-8',errors='replace');bad.append(n)
  p=s.split(',',8);nums=list(map(int,p[:8]));xs=nums[0::2];ys=nums[1::2]
  out.append({'line_index':len(out),'text':p[8].strip(),'xmin':min(xs),'xmax':max(xs),'ymin':min(ys),'ymax':max(ys)})
 return out,blank,bad
records=[];shared_ticket={};blank_files=[];bad_files=[]
for ep in sorted((root/'test'/'entities').glob('*.txt')):
 ticket=ep.stem;e=json.loads(ep.read_text(encoding='utf8'));shared=is_shared(norm(e.get('company','')));shared_ticket[ticket]=shared
 ls,blanks,bad=read_box(root/'test'/'box'/f'{ticket}.txt')
 if blanks:blank_files.append((ticket,blanks))
 if bad:bad_files.append((ticket,bad))
 labs,ign,diag=g['label_ticket'](ls,e)
 for l,y,b in zip(ls,labs,ign):records.append({'ticket_id':ticket,'text':l['text'],'label':y,'ignored':bool(b),'shared_company':shared})
test=pd.DataFrame(records);ev=test.loc[~test.ignored].copy();print('tickets',len(shared_ticket),'shared',sum(shared_ticket.values()),'unshared',len(shared_ticket)-sum(shared_ticket.values()))
print('line_counts',len(test),int(test.ignored.sum()),len(ev),'supports',ev.label.value_counts().to_dict())
print('blank_files',blank_files,'invalid_utf8_files',bad_files,'invalid_lines',sum(len(v) for _,v in bad_files))
train_groups=set(train.company_group)
print('supports_shared',ev.loc[ev.shared_company].label.value_counts().to_dict(),'supports_unshared',ev.loc[~ev.shared_company].label.value_counts().to_dict())
model=Pipeline([('tfidf',TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5))),('clf',LinearSVC(C=1.0,max_iter=5000))])
model.fit(train.text.fillna('').astype(str),train.label);ev['pred']=model.predict(ev.text.fillna('').astype(str));labels=['company','date','address','total','otro']
for name,sub in [('shared',ev.loc[ev.shared_company]),('unseen',ev.loc[~ev.shared_company])]:
 print('SUBSET',name,'n',len(sub),'macro',f1_score(sub.label,sub.pred,labels=labels,average='macro',zero_division=0),'supports',sub.label.value_counts().to_dict());print(classification_report(sub.label,sub.pred,labels=labels,zero_division=0,digits=4))

