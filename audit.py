from pathlib import Path
from evaluate import normalize_answer,load_predictions
import json,random,collections,sys,subprocess,hashlib
root=Path(sys.argv[1])
data=Path(sys.argv[2])
for name,digest in json.loads(Path('kit_sha256.json').read_text()).items():
    assert hashlib.sha256((data/name).read_bytes()).hexdigest()==digest,name
dev=list(map(json.loads,(data/'data/dev.jsonl').read_text(encoding='utf8').splitlines()))
fam=collections.defaultdict(list)
for r in dev: fam[r['family']].append(r)
rng=random.Random(42)
sample=[r for f in sorted(fam) for r in rng.sample(fam[f],25)]
sets=[]
for task,rows in [('base200',sample),('tuned200',sample),('tuned1000',dev)]:
    p=root/task
    inputs=root/(task+'.jsonl')
    inputs.write_text(''.join(json.dumps({k:r[k] for k in ('id','question')})+'\n' for r in rows),encoding='utf8')
    subprocess.run([sys.executable,'validate.py',p/'predictions.csv',inputs,p/'generations.jsonl'],check=True)
    pred=load_predictions(p/'predictions.csv')
    def norm(r,a): return normalize_answer(a,r['answer_type'])
    correct={r['id'] for r in rows if norm(r,pred[r['id']]) and norm(r,pred[r['id']])==norm(r,r['answer'])}
    print(task,len(correct),collections.Counter(r['difficulty'] for r in rows if r['id'] in correct))
    sets.append(correct)
a,b,c=sets
print('both, gained, lost',len(a&b),len(b-a),len(a-b))
print('difficulty totals',collections.Counter(r['difficulty'] for r in dev))
print('blanks',collections.Counter(r['family'] for r in dev if not pred[r['id']]))

