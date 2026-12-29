"""Reusable C variant test data and exact integer reference in Q7 units."""
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from reference import step, unpack, pack

NAMES = ('10-3-1', '10-6-3-2', '10-50-1')
BUILD = HERE.parents[2]/'build'/'full_chain'/'variants'


def layout(name):
    dims = list(map(int, name.split('-')))
    assert name in NAMES
    layers, size = [], 0
    for n, m in zip(dims, dims[1:]):
        layers.append((size, n, m))
        size += (n+1)*m
    return layers, size


def tests(name, layers, size):
    # Original 6 training + 2 frozen samples. Check the independent model against
    # the repository's JavaScript reference after every update before simulating.
    lines = (HERE/'fixtures'/(name+'.txt')).read_text().splitlines()
    assert int(lines[0]) == len(lines)-1 == 9
    initial = unpack(lines[1].split()[1], size)
    p, samples, outputs = initial, [], layers[-1][2]
    for line in lines[2:]:
        train, x, target, result, updated = line.split()
        item = int(train), unpack(x,10), int(target,16), 0
        train, x, target, _ = item
        scores, p, _ = step(p,x,target,train,layers)
        assert scores == unpack(result,outputs) and p == unpack(updated,size)
        samples.append(item)
    yield initial,samples

    # Force all outputs one unrounded product unit below, on, and above
    # each derivative boundary. Use a target that exposes the wrong decision.
    for boundary in (0, 16384):
        for d in (-1, 0, 1):
            p = [0]*size
            for off,n,m in layers[:-1]:
                p[off]=128
            off,n,m = layers[-1]
            for row in range(m):
                p[off+n*row] = d
                p[off+n*m+row] = boundary//128
            x = [1]+[0]*9
            target = 1 if not boundary else (2 if m==2 else 0)
            assert step(p,x,target,True,layers)[2] == [boundary+d]*m
            yield p,[(1,x,target,0),(0,x,0,0)]

    # Equal and opposite contributions, with saturated positive/negative weights.
    p = [0]*size
    for off,n,m in layers:
        for row in range(m):
            for col in range(n-n%2):
                p[off+row*n+col] = (-1 if (row+col)%2 else 1)*128
            p[off+n*m+row] = 64
    yield p,[(1,[128]*10,1,0),(1,[-128]*10,2 if outputs==2 else 0,0),
             (1,[0]*10,1,0),(0,[128]*10,0,0)]

    # The wide output neuron also sees same-sign extremes, including a
    # near-cancelling case whose result depends on the last few digits.
    if name == '10-50-1':
        off,n,m = layers[-1]
        for sign in (-1,1):
            p = [0]*size
            p[500:550]=[128]*50
            p[off:off+n]=[sign*128]*n
            yield p,[(1,[0]*10,1,0),(0,[0]*10,0,0)]
        p = [0]*size
        p[500:550] = [125,127]*25
        p[off:off+n] = [-127,126]*25
        yield p,[(1,[0]*10,1,0),(1,[0]*10,0,0)]

    rng=random.Random(20261225)
    for limit in (128,20):
        p=[rng.randint(-limit,limit) for _ in range(size)]
        for off,n,m in layers:
            p[off+n*m:off+n*m+m]=[48]*m
        samples=[]
        for j in range(16):
            train=int(j not in (3,8,14))
            x=[rng.randint(-128,128) for _ in range(10)]
            label=(int(j%2==0) if outputs==1 else 1<<(j%2)) if train else 0
            samples.append((train,x,label,70 if j==6 else 0))
        yield p,samples


def generate(name, dest=None):
    layers,size=layout(name)
    snapshots, commands, records = [],[],[]
    probe=None
    for group,(p,items) in enumerate(tests(name,layers,size)):
        commands.append(f'2 {len(snapshots)} 0 0 0 0 0')
        snapshots.append(p)
        for train,x,label,gap in items:
            scores,q,raw=step(p,x,label,train,layers)
            gates=sum(int(0<v<16384)<<i for i,v in enumerate(raw))
            commands.append(f'{train} {len(snapshots)} {pack(x):x} {label:x} {pack(scores):x} {gap} {gates}')
            if group==0 and train and probe is None:
                first=layers[1][0]
                a=max(range(first),key=lambda j: (abs(q[j]-p[j]),j>=10*layers[0][2],abs(q[j])))
                if p[a]!=q[a]:
                    probe=dict(index=a, example=len(records), before=p[a], after=q[a])
            records.append(dict(train=train, scores=scores, gap=gap, group=group))
            snapshots.append(q)
            p=q
    assert probe is not None and probe['example']<6
    if dest is not None:
        dest.mkdir(parents=True,exist_ok=True)
        (dest/'commands.txt').write_text('\n'.join(commands)+'\n')
        (dest/'expected.hex').write_text(''.join(f'{v&511:03x}\n' for s in snapshots for v in s))
    return records, probe, size*len(snapshots)


if __name__=='__main__':
    for name in NAMES:
        records,probe,words=generate(name,BUILD/name)
        print(name,len(records),sum(r['train'] for r in records),probe,words)
