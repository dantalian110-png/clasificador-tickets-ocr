"""Pure labeling and geometry helpers for SROIE ticket boxes."""
from decimal import Decimal
from difflib import SequenceMatcher
import re
import unicodedata

COMPANY_ZONE = 0.39697610635556696
ADDRESS_ZONE = 0.50

def norm(s):
    return ''.join(c for c in unicodedata.normalize('NFKD', str(s)).upper() if c.isalnum())

def parse_box_text(text):
    """Parse box annotation contents without filesystem side effects."""
    out=[]
    for idx, raw in enumerate(str(text).splitlines()):
        parts=raw.split(',',8)
        nums=list(map(int, parts[:8])); xs=nums[0::2]; ys=nums[1::2]
        out.append({'line_index':idx,'text':parts[8].strip(),'xmin':min(xs),'xmax':max(xs),'ymin':min(ys),'ymax':max(ys)})
    return out

def height(l): return max(1,l['ymax']-l['ymin'])
def center(l): return (l['ymin']+l['ymax'])/2
def overlap(a,b): return max(0,min(a['ymax'],b['ymax'])-max(a['ymin'],b['ymin']))
def same_row(a,b,factor=.5): return overlap(a,b)>=max(5,factor*min(height(a),height(b)))

def amounts(s):
    clean=re.sub(r'\b(?:MYR|RM|DH)\b|\$','',s,flags=re.I)
    return [Decimal(m.group(1).replace(',','')) for m in re.finditer(r'(?<![\d.])([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)\.\d{1,2})(?![\d.])',clean)]

def amount_value(s):
    vals=amounts(str(s)); return vals[0] if vals else None

def total_markers(ls):
    return [i for i,l in enumerate(ls) if re.search(r'TOTAL|JUMLAH',l['text'],re.I) and not re.search(r'SUB\s*-?\s*TOTAL|TOTAL\s*(?:QTY|DISC)',l['text'],re.I)]

def rows_geometric(ls):
    rows=[]
    for i,l in sorted(enumerate(ls),key=lambda z:(center(z[1]),z[1]['xmin'],z[0])):
        choices=[]
        for r,row in enumerate(rows):
            medc=sorted(center(ls[j]) for j in row)[len(row)//2]
            medh=sorted(height(ls[j]) for j in row)[len(row)//2]
            if abs(center(l)-medc)<=.5*min(height(l),medh): choices.append((abs(center(l)-medc),r))
        if choices: rows[min(choices)[1]].append(i)
        else: rows.append([i])
    return [sorted(row,key=lambda j:(ls[j]['xmin'],ls[j]['ymin'],j)) for row in sorted(rows,key=lambda r:sum(center(ls[j]) for j in r)/len(r))]

def date_in_line(raw,text):
    raw=str(raw).strip(' ()'); parts=re.findall(r'\d+',raw); compact=re.sub(r'\D','',raw)
    if len(parts)==1 and len(compact) in (6,8):
        if re.search(r'(?<!\d)'+re.escape(compact)+r'(?!\d)',text): return True
        if len(compact)==8 and compact[:2] in ('19','20'):
            y,m,d=compact[:4],compact[4:6],compact[6:8]
            for a,b,c in ((d,m,y),(m,d,y),(y,m,d),(y,d,m)):
                yp=rf'(?:{re.escape(c)}|{re.escape(c[-2:])})' if len(c)==4 else re.escape(c)
                if re.search(rf'(?<!\d)0?{int(a)}[-/.]0?{int(b)}[-/.]{yp}(?!\d)',text): return True
    if len(parts)>=3:
        variants=[parts[:3]]
        if len(parts[0])==4: variants.append([parts[2],parts[1],parts[0]])
        else: variants.append([parts[1],parts[0],parts[2]])
        for a,b,c in variants:
            yearpat=rf'(?:{re.escape(c)}|{re.escape(c[-2:])})' if len(c)==4 else rf'(?:{re.escape(c)}|20{re.escape(c)}|19{re.escape(c)})'
            if re.search(rf'(?<!\d)0?{int(a)}[-/.]0?{int(b)}[-/.]{yearpat}(?!\d)',text): return True
    if re.search(r'[A-Z]',raw,re.I):
        words=re.findall(r'[A-Z]+',raw.upper()); month=next((w for w in words if w[:3] in {'JAN','FEB','MAR','APR','MAY','JUN','JUL','AUG','SEP','OCT','NOV','DEC'}),None)
        nums=re.findall(r'\d+',raw)
        if month and len(nums)>=2:
            sep=r'[\s,/-]+'
            pats=(rf'(?<![A-Z0-9]){re.escape(nums[0])}{sep}{month}{sep}{re.escape(nums[-1])}(?![A-Z0-9])',rf'(?<![A-Z0-9]){month}{sep}{re.escape(nums[0])}{sep}{re.escape(nums[-1])}(?![A-Z0-9])')
            if any(re.search(p,text,re.I) for p in pats):return True
    return False

def label_ticket(ls,e,company_zone=COMPANY_ZONE,address_zone=ADDRESS_ZONE):
    candidates=[set() for _ in ls]; ignore=[False]*len(ls); diag={'reliable_total':False,'empty_total':False}
    company=norm(e.get('company','')); address=norm(e.get('address','')); date=str(e.get('date','')).strip()
    ymax=max((l['ymax'] for l in ls),default=1) or 1
    for i,l in enumerate(ls):
        t=norm(l['text']); r=SequenceMatcher(None,t,company).ratio() if company else 0
        if company and (r>=.9 or company in t): candidates[i].add('company')
        elif company and len(t)>=4 and t in company and l['ymin']/ymax<=company_zone and t not in address: candidates[i].add('company')
    spatial=[i for row in rows_geometric(ls) for i in row]; best=None
    for start in range(len(spatial)):
        for width in range(2,7):
            inds=spatial[start:start+width]
            if len(inds)<width: break
            if not company or ls[inds[0]]['ymin']/ymax>company_zone: continue
            pieces=[norm(ls[i]['text']) for i in inds]; joined=''.join(pieces)
            if len(joined)<max(8,.7*len(company)):continue
            sm=SequenceMatcher(None,joined,company); ratio=sm.ratio()
            if ratio<.9:continue
            matched=set()
            for b in sm.get_matching_blocks():matched.update(range(b.a,b.a+b.size))
            pos=0; per=[]
            for i,p in zip(inds,pieces):
                n=sum(k in matched for k in range(pos,pos+len(p)));per.append((i,p,n));pos+=len(p)
            score=(ratio,-width)
            if best is None or score>best[0]:best=(score,per)
    if best:
        for i,p,n in best[1]:
            if n>=min(3,len(p)) and n/max(1,len(p))>=.5:candidates[i].add('company')
    for i,l in enumerate(ls):
        if date_in_line(date,l['text']):candidates[i].add('date')
        t=norm(l['text'])
        if address and len(t)>=4 and t in address and l['ymin']/ymax<=address_zone:candidates[i].add('address')
    tv=amount_value(e.get('total','')); markers=total_markers(ls)
    matching=[i for i,l in enumerate(ls) if tv is not None and tv in amounts(l['text'])]
    reliable={i for i in matching if any(same_row(ls[i],ls[j]) for j in markers)}
    diag.update(reliable_total=bool(reliable),empty_total=tv is None)
    for i in matching:
        if i in reliable:candidates[i].add('total')
        elif reliable:candidates[i].add('hard_negative')
        else:ignore[i]=True
    for i,c in enumerate(candidates):
        if 'company' in c and 'address' in c:ignore[i]=True
    priority=('total','date','company','address')
    labels=[next((y for y in priority if y in c),'otro') for c in candidates]
    return labels,ignore,diag

def entity_group(company):
    # Drop registration identifiers and legal suffixes so common name variants share a group.
    s = re.sub(r'\(\s*\d+\s*[-/]\s*[A-Z0-9]+\s*\)', ' ', str(company).upper())
    s = norm(s)
    for suffix in ('SDNBHD','SDNBERHAD','BERHAD','BHD','SDN','SB','CO'):
        if s.endswith(suffix): s=s[:-len(suffix)]
    return s
