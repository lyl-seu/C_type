"""Read only captured VCD data. The interface is sampled just before each edge.
Registered done and scores are captured after that edge's register updates.
"""
from pathlib import Path

import csv
import json
import sys

PINS = ('clk accept ready train f1 f2 f3 score_v d3 d2 d1 w3 w2 w1 both '
        'read_idx write_idx read_pair write_pair done scores sp sn d3p d3n').split()


def trace(file):
    ids, state, events, samples = {}, {}, [], []
    time = None
    pending = {}

    def flush():
        if time is None:
            return
        rising = state.get('clk') == 0 and pending.get('clk') == 1
        old = state.copy() if rising else None
        state.update(pending)
        if pending:
            events.append((time, state.copy()))
        if rising:
            row = {'time_ps': time, **old}
            for name in ('done','scores'):
                row[name] = state[name]
            samples.append(row)
        pending.clear()

    with file.open() as stream:
        for line in stream:
            line = line.strip()
            if line.startswith('$var '):
                _, _, _, key, name, *_ = line.split()
                if name in PINS:
                    ids[key] = name
            elif line.startswith('#'):
                flush()
                time = int(line[1:])
            elif time is not None and line and line[0] in 'b01xz':
                if line[0] == 'b':
                    value, key = line[1:].split()
                else:
                    value, key = line[0], line[1:]
                if key in ids:
                    pending[ids[key]] = None if 'x' in value or 'z' in value else int(value,2)
    flush()
    first = next(i for i, s in enumerate(samples) if s['accept'])
    for i, row in enumerate(samples):
        row['cycle'] = i - first
    assert set(ids.values()) == set(PINS)
    return samples, events


def number(ds):
    assert len(ds) == 8 and set(ds) <= {0, 1, 2}
    return sum((1 if d==2 else -1 if d==1 else 0) * (128 >> i) for i, d in enumerate(ds))


def analyze(folder):
    rows, events = trace(folder/'full_train.vcd')
    with (folder/'edges.csv').open('w', newline='') as f:
        w = csv.DictWriter(f,fieldnames=['cycle','time_ps']+PINS)
        w.writeheader()
        w.writerows(rows)
    on = lambda signal: [r['cycle'] for r in rows if r[signal]]
    start, done = on('accept'), on('done')
    assert len(start)==len(done)
    period = rows[1]['time_ps']-rows[0]['time_ps']
    assert all(r['time_ps']-rows[i]['time_ps']==period for i,r in enumerate(rows[1:]))
    times = {r['cycle']: r for r in rows}
    mode = [times[x]['train'] for x in start]
    latencies = [b-a for a,b in zip(start,done)]
    assert latencies == [59 if train else 35 for train in mode]
    assert all(b-a == 54 for a,b in zip(start[:6],start[1:7]))
    boundaries = [i for i,t in enumerate(start[1:]) if mode[i] and t-start[i]==54]
    overlap = on('both')
    assert overlap == [start[i+1]+k for i in boundaries for k in range(1,6)]
    w = [r for r in rows if r['w1']][:8]
    f = [r for r in rows if r['f1']]
    digits = [r['write_pair'] for r in w]
    assert digits == [r['read_pair'] for r in f[8:16]]
    assert [r['write_idx'] for r in w] == [r['read_idx'] for r in f[8:16]] == list(range(8))
    before, after = number([r['read_pair'] for r in f[:8]]), number(digits)
    assert (before, after) == (40,42)
    windows = {}
    for name in 'f1 f2 f3 score_v d3 d2 d1 w3 w2 w1 both'.split():
        v = on(name)
        windows[name] = [v[0], v[4 if name=='both' else 7]]
    metrics = dict(period_ps=period, origin_ps=times[0]['time_ps'], samples=len(start),
                   training=sum(mode), first8_starts=start[:8], first8_done=done[:8],
                   interval=start[1]-start[0], latency=latencies[0], inference=latencies[6],
                   overlapping_pairs=len(boundaries), overlap_cycles=len(overlap),
                   windows=windows, address923=dict(previous=before, updated=after, rails=digits))
    (folder/'measured.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print('VCD verified',metrics)
    return rows, events, metrics


if __name__ == '__main__':
    analyze(Path(sys.argv[1] if len(sys.argv)>1 else 'build/full_chain'))
