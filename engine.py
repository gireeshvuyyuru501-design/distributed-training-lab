import math, random, statistics, hashlib, json, sqlite3, tempfile, pathlib, collections, time, heapq, re, itertools, hmac
from statistics import mean, median

def result(metrics, chart, points, columns, rows, note):
    return dict(metrics=metrics, chart=chart, points=points, columns=columns, rows=rows, note=note)
def pct(x): return f'{100*x:.1f}%'
def f(x): return f'{x:.3f}'
def mae(a,b): return mean(abs(x-y) for x,y in zip(a,b))
def accuracy(a,b): return mean(x==y for x,y in zip(a,b))
def sigmoid(x): return 1/(1+math.exp(-max(-30,min(30,x))))
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def percentile(a,q): return sorted(a)[min(len(a)-1,max(0,math.ceil(q*len(a))-1))]

def run(s):
    rng=random.Random(163);data=[(rng.uniform(-2,2),rng.uniform(-2,2)) for _ in range(240)];data=[(x,2*x+.3+rng.gauss(0,.2)) for x,_ in data];rows=[];points=[]
    for workers in [1,2,4,8,16]:
        w=b=0.;parts=[data[i::workers] for i in range(workers)]
        for epoch in range(16):
            local=[(sum(2*(w*x+b-y)*x for x,y in part),sum(2*(w*x+b-y) for x,y in part)) for part in parts];w-=.12*sum(a for a,c in local)/len(data);b-=.12*sum(c for a,c in local)/len(data)
        loss=mean((w*x+b-y)**2 for x,y in data);single=16*len(data)*.04;modeled=16*(len(data)/workers*.04+(.4+s*.1)*math.log2(workers));rows.append((workers,round(loss,6),round(modeled,2),round(single/modeled,2),round(w,4)));points.append((str(workers),single,modeled))
    assert max(x[1] for x in rows)-min(x[1] for x in rows)<1e-5
    return result([('Training rows','240','Synthetic regression'),('Configurations','5','Synchronous gradient reduction'),('Final MSE',f(rows[0][1]),'Same objective across worker counts'),('Best modeled speedup',f'{max(x[3] for x in rows)}×','Communication cost included')],('Modeled training time (ms)','Single worker','Parallel estimate'),points,['Workers','MSE','Modeled ms','Speedup','Slope'],rows,'Sequential sharded gradient simulation, not actual distributed training, Ray or DeepSpeed. Timings are modeled.')
