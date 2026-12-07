"""Synthetic data governance benchmark. No customer data or implicit paid calls."""
import argparse, json, random, time, urllib.request, os, concurrent.futures, math, hashlib
from pathlib import Path
LABELS = {'email':'PII','salary':'CONFIDENTIAL','sku':'PUBLIC','diagnosis':'PHI','password':'SECRET','unknown':'REVIEW'}
SYSTEM = 'Classify the field description as PII, CONFIDENTIAL, PUBLIC, PHI, SECRET or REVIEW. Return only JSON with key label. If uncertain use REVIEW.'
def generate():
    # Hold out entire wording families, not random rows from the same template.
    templates = {'train':['Column {x} in table {n}','Field storing {x} for record {n}','Attribute {x} of entity {n}'], 'validation':['Catalog entry {n}: {x}'], 'test':['Data dictionary {n} describes {x}','Audit inventory {n} contains {x}']}
    Path('data').mkdir(exist_ok=True)
    for split, patterns in templates.items():
        rows=[]
        for pattern in patterns:
            for x,label in LABELS.items():
                for n in range(40 if split=='train' else 10):
                    rows.append({'id':f'{split}-{len(rows)}','prompt':pattern.format(x=x,n=n),'label':label})
        random.Random(42).shuffle(rows)
        Path(f'data/{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
def read(path): return [json.loads(s) for s in Path(path).read_text().splitlines()]
def score(text,label):
    try:
        obj=json.loads(text); valid=isinstance(obj,dict) and set(obj)=={'label'} and obj['label'] in LABELS.values()
        return valid, bool(valid and obj['label']==label)
    except (ValueError,TypeError): return False,False
def request(row,args):
    start=time.perf_counter(); usage={}; error=None; output=''
    try:
        if args.mode=='rules':
            hits=[v for k,v in LABELS.items() if k in row['prompt'].lower().split()]; output=json.dumps({'label':hits[0] if len(hits)==1 else 'REVIEW'})
        else:
            payload={'model':args.model,'messages':[{'role':'system','content':SYSTEM},{'role':'user','content':row['prompt']}], 'max_tokens':64,'temperature':0}
            key=os.environ.get(args.key_env,''); headers={'Content-Type':'application/json'}
            if key: headers['Authorization']='Bearer '+key
            req=urllib.request.Request(args.url.rstrip('/')+'/chat/completions',json.dumps(payload).encode(),headers)
            with urllib.request.urlopen(req,timeout=60) as resp: result=json.load(resp)
            output=result['choices'][0]['message']['content']; usage=result.get('usage') or {}
    except Exception as exc: error=type(exc).__name__
    valid,correct=score(output,row['label'])
    return {'id':row['id'],'expected':row['label'],'output':output,'valid':valid,'correct':correct,'seconds':time.perf_counter()-start,'error':error,'input_tokens':usage.get('prompt_tokens'),'output_tokens':usage.get('completion_tokens')}
def percentile(xs,p): return sorted(xs)[max(0,math.ceil(len(xs)*p)-1)]
def run(args):
    rows=read(args.data); assert rows and args.concurrency>0 and args.repeat>0
    if args.mode=='api' and not args.allow_remote and not args.url.startswith(('http://127.0.0.1:','http://localhost:')): raise SystemExit('Remote calls require --allow-remote; charges may apply')
    start=time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results=list(pool.map(lambda r:request(r,args),rows*args.repeat))
    elapsed=time.perf_counter()-start; n=len(results); accepted=sum(r['correct'] and r['seconds']<=args.slo for r in results)
    cost=None
    if args.gpu_hour is not None: cost=args.gpu_hour*elapsed/3600
    elif args.input_price is not None and args.output_price is not None and all(r['input_tokens'] is not None and r['output_tokens'] is not None for r in results): cost=sum(r['input_tokens']*args.input_price+r['output_tokens']*args.output_price for r in results)/1e6
    summary={'name':args.name,'mode':args.mode,'model':args.model,'dataset_sha256':hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),'concurrency':args.concurrency,'repeat':args.repeat,'requests':n,'elapsed_seconds':elapsed,'accuracy':sum(r['correct'] for r in results)/n,'schema_validity':sum(r['valid'] for r in results)/n,'errors':sum(bool(r['error']) for r in results),'p95_seconds':percentile([r['seconds'] for r in results],.95),'requests_per_second':n/elapsed,'goodput':accepted/elapsed,'accepted':accepted,'slo_seconds':args.slo,'estimated_cost':cost,'cost_per_accepted':cost/accepted if cost is not None and accepted else None}
    path=Path(args.out); path.mkdir(parents=True,exist_ok=True); (path/'summary.json').write_text(json.dumps(summary,indent=2)); (path/'requests.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results)); print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True); sub.add_parser('generate'); r=sub.add_parser('run')
    for key,default in [('name','rules'),('mode','rules'),('model',''),('url','http://127.0.0.1:8000/v1'),('key-env','OPENAI_API_KEY'),('data','data/test.jsonl'),('out','runs/rules')]: r.add_argument('--'+key,default=default)
    for key,default in [('concurrency',1),('repeat',1)]: r.add_argument('--'+key,type=int,default=default)
    for key,default in [('slo',5.),('gpu-hour',None),('input-price',None),('output-price',None)]: r.add_argument('--'+key,type=float,default=default)
    r.add_argument('--allow-remote',action='store_true'); a=p.parse_args(); generate() if a.cmd=='generate' else run(a)
