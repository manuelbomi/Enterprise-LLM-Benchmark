"""Plot only actual recorded runs; missing cost is not zero."""
import json,sys
from pathlib import Path
import matplotlib.pyplot as plt
rows=[json.loads(Path(p).read_text()) for p in sys.argv[1:]]
assert rows and len({r['dataset_sha256'] for r in rows})==1, 'Compare the same dataset'
fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
for ax,(key,title) in zip(axes.flat,[('accuracy','Exact label accuracy'),('p95_seconds','P95 end-to-end latency (s)'),('goodput','Accepted outputs / second'),('cost_per_accepted','Estimated USD / accepted output')]):
    vals=[r for r in rows if r[key] is not None]; ax.bar([r['name'] for r in vals],[r[key] for r in vals]); ax.set_title(title); ax.tick_params(axis='x',rotation=15); ax.grid(axis='y',alpha=.2)
    if not vals: ax.text(.5,.5,'Not measured',ha='center',transform=ax.transAxes)
fig.suptitle('Recorded synthetic benchmark — not customer production traffic'); fig.savefig('docs/images/results.png',dpi=160)
