"""Build the weakly labeled line table and print data-quality diagnostics."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import re

import pandas as pd

from audit_v1 import (
    ADDRESS_ZONE, amount_value, amounts, center, entity_group, height,
    label_ticket, norm, overlap, parse_box_text, same_row, total_markers,
)
from dataset_paths import get_sroie_root


def main():
    try:
        root = get_sroie_root()
    except RuntimeError as exc:
        raise SystemExit(f"Error: {exc}")
    records=[]; ticket_data=[]; counts=Counter(); missing=Counter(); missing_any=0; ignored=0

    for ep in sorted((root/'train'/'entities').glob('*.txt')):
        ticket=ep.stem; ent=json.loads(ep.read_text(encoding='utf-8')); lines=parse_box_text((root/'train'/'box'/f'{ticket}.txt').read_text(encoding='utf-8'))
        labels,mask,diag=label_ticket(lines,ent); group=entity_group(ent.get('company',''))
        ticket_data.append((ticket,ent,lines,labels,mask,diag))
        for l,y,ig in zip(lines,labels,mask):
            records.append({'ticket_id':ticket,'line_index':l['line_index'],'text':l['text'],'label':y,'ignored':bool(ig),'company_group':group})
            if ig: ignored+=1
            else: counts[y]+=1
        pos={y for y,ig in zip(labels,mask) if not ig and y in {'company','date','address','total'}}
        for y in ('company','date','address','total'):
            if y not in pos:missing[y]+=1
        if not pos:missing_any+=1

    df=pd.DataFrame(records)
    assert len(df)==33626
    assert sum(counts.values())==int((~df['ignored']).sum())
    out=Path(__file__).resolve().parent.parent/'outputs';out.mkdir(exist_ok=True)
    csv=out/'sroie_train_lines_v1.csv';df.to_csv(csv,index=False,encoding='utf-8-sig')
    print('CSV',csv,'rows',len(df),'eligible',int((~df.ignored).sum()),'ignored',int(df.ignored.sum()))
    print('COUNTS',dict(counts),'ASSERT_SUM',sum(counts.values()),'ALL',sum(counts.values())+int(df.ignored.sum()))
    print('MISSING_TICKETS_BY_CLASS',dict(missing),'MISSING_ALL',missing_any)
    print('TICKET_TOTAL_STATUS',dict(Counter('empty' if d['empty_total'] else 'reliable' if d['reliable_total'] else 'no_reliable' for *_,d in ticket_data)))
    # Detail on ignored amount candidates in reliable total tickets: sample 10 with nearest textual/vertical hints.
    hard=[]
    for t,e,ls,labs,mask,diag in ticket_data:
        if not diag['reliable_total']:continue
        tv=amount_value(e.get('total',''))
        for i,l in enumerate(ls):
            if tv is None or tv not in amounts(l['text']) or labs[i]!='otro':continue
            left=[m for m in ls if m['xmax']<=l['xmin'] and same_row(l,m)]
            left=max(left,key=lambda x:x['xmax']) if left else None
            near=sorted([(abs(center(l)-center(m)),m['text']) for m in ls if re.search(r'AMOUNT|DUE|PAYABLE|BALANCE|TOTAL|JUMLAH',m['text'],re.I)],key=lambda x:x[0])[:2]
            hard.append((t,i+1,l['text'],left['text'] if left else '',near))
    print('HARD_NEGATIVE_COUNT',len(hard),'SAMPLE10',hard[:10])
    # 47 unresolved checks: totals marker exists anywhere, glued amount, JUMLAH.
    unresolved=[]
    for t,e,ls,labs,mask,diag in ticket_data:
        if not diag['empty_total'] and not diag['reliable_total'] and any(amount_value(e.get('total','')) in amounts(l['text']) for l in ls):unresolved.append((t,e,ls))
    print('UNRESOLVED',len(unresolved),'HAS_TOTAL_TOKEN',sum(any('TOTAL' in l['text'].upper() for l in ls) for _,_,ls in unresolved),'GLUED',sum(any(re.search(r'TOTAL\s*(?:RM|MYR)?\s*'+re.escape(str(amount_value(e.get('total','')))),l['text'],re.I) for l in ls) for _,e,ls in unresolved),'JUMLAH',sum(any('JUMLAH' in l['text'].upper() for l in ls) for _,_,ls in unresolved))
    # Address misses: test whether fragments exist below prior zone, to quantify zone suspicion.
    addr_miss=[]
    for t,e,ls,labs,mask,diag in ticket_data:
        if not e.get('address') or any(y=='address' and not ig for y,ig in zip(labs,mask)):continue
        an=norm(e['address']); hits=[(i+1,l['text'],round(l['ymin']/max(1,max(x['ymax'] for x in ls)),3)) for i,l in enumerate(ls) if len(norm(l['text']))>=4 and norm(l['text']) in an]
        below=[h for h in hits if h[2]>ADDRESS_ZONE]
        addr_miss.append((t,e.get('address'),hits[:6],below[:6]))
    print('ADDRESS_MISSES',len(addr_miss),'WITH_FRAGMENT_OUTSIDE_ZONE',sum(bool(x[3]) for x in addr_miss),'SAMPLES',addr_miss[:8])
    # Compare relaxed total candidates globally and provide changed-ticket/line list for false positive audit.
    extra=[]
    for t,e,ls,labs,mask,diag in ticket_data:
        tv=amount_value(e.get('total',''))
        if tv is None:continue
        ms=total_markers(ls)
        for i,l in enumerate(ls):
            if tv not in amounts(l['text']):continue
            strict=any(same_row(l,ls[j]) for j in ms)
            relaxed=any(overlap(l,ls[j])/min(height(l),height(ls[j]))>=.3 or abs(center(l)-center(ls[j]))<=height(l) for j in ms)
            if relaxed and not strict:extra.append((t,i+1,l['text'],[(j+1,ls[j]['text']) for j in ms if overlap(l,ls[j])/min(height(l),height(ls[j]))>=.3 or abs(center(l)-center(ls[j]))<=height(l)]))
    print('RELAXED_EXTRA_LINES',len(extra),'TICKETS',len(set(x[0] for x in extra)),'EXAMPLES',extra[:20])
    # Text only oracle collision/error count on eligible lines.
    hist=defaultdict(Counter)
    for r in records:
        if not r['ignored']:hist[r['text']][r['label']]+=1
    oracle_errors=sum(sum(c.values())-max(c.values()) for c in hist.values())
    print('TEXT_ONLY',len(hist),'CONFLICTING_TEXTS',sum(len(c)>1 for c in hist.values()),'ORACLE_ERRORS',oracle_errors,'ORACLE_CEILING_ACC',1-oracle_errors/33509,'MAJORITY_ACC',counts['otro']/33509)



if __name__ == "__main__":
    main()
