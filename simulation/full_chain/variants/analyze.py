"""Check actual control pulses, address order and score words in the VCD."""
import csv
import json
from cases import NAMES, BUILD, generate, layout, pack
from waveform import trace, number, PINS


def measure(name,folder):
    records,probe,_=generate(name)
    layers,size=layout(name)
    rows,_=trace(folder/'full_train.vcd')
    with (folder/'edges.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['cycle','time_ps']+PINS)
        writer.writeheader()
        writer.writerows(rows)
    data={row['cycle']:row for row in rows}
    period=data[1]['time_ps']-data[0]['time_ps']
    assert all(data[t]['time_ps']==data[0]['time_ps']+t*period for t in data)
    def ticks(pin):
        return [t for t in data if data[t][pin]]
    starts,done=ticks('accept'),ticks('done')
    assert len(starts)==len(done)==len(records)
    train=[r['train'] for r in records]
    assert [data[t]['train'] for t in starts]==train
    assert all(data[t]['scores']==pack(r['scores']) for t,r in zip(done,records))
    latency=done[0]-starts[0]
    inference=done[6]-starts[6]
    interval=starts[1]-starts[0]
    assert all(b-a==(latency if v else inference) for a,b,v in zip(starts,done,train))
    assert all(b-a==interval for a,b in zip(starts[:6],starts[1:7]))
    # A separate timing check protects against accidental bubbles in the datapath.
    delay={1:6,2:7,3:7,6:8,10:9,50:10}
    expected_infer=8+sum(delay[n] for _,n,_ in layers)
    expected_latency=expected_infer+8+sum(delay[m] for _,_,m in layers[1:])
    assert (latency,interval,inference)==(expected_latency,expected_latency-5,expected_infer)
    windows={}
    forward=['f1','f2','f3','score_v'] if len(layers)==3 else ['f1','f3','score_v']
    backward=['d3','d2','d1','w3','w2','w1'] if len(layers)==3 else ['d3','d1','w3','w1']
    if len(layers)==2:
        assert not any(ticks(p) for p in ('f2','d2','w2'))
    for pin in forward+backward:
        actual=ticks(pin)
        first=actual[0]
        assert actual==[t+first+k for t,v in zip(starts,train) if v or pin in forward for k in range(8)],pin
        windows[pin]=[first,first+7]
    assert windows['f1'][0]==1 and windows['d3'][0]==windows['score_v'][0]+4
    assert windows['w1'][1]==latency
    for layer in ('3','2','1'):
        if 'w'+layer in windows:
            assert windows['w'+layer][0]==windows['d'+layer][0]+4
    overlaps=[]
    for i,(a,b) in enumerate(zip(starts,starts[1:])):
        # An intentional input stall or a new model leaves no overlapping tail.
        if not train[i] or records[i]['group']!=records[i+1]['group'] or records[i+1]['gap']:
            assert b>done[i]
            continue
        assert b-a==interval
        overlaps.extend(range(b+1,done[i]+1))
    assert ticks('both')==overlaps and len(overlaps)%5==0
    assert all(data[t]['write_idx']==data[t]['read_idx']+3 for t in overlaps)
    windows['both']=[overlaps[0],overlaps[4]]
    i=probe['example']
    w0=starts[i]+windows['w1'][0]
    r0=starts[i+1]+1
    assert r0-w0==3
    written=[data[w0+k]['write_pair'] for k in range(8)]
    assert written==[data[r0+k]['read_pair'] for k in range(8)]
    assert [data[w0+k]['write_idx'] for k in range(8)]==list(range(8))
    assert [data[r0+k]['read_idx'] for k in range(8)]==list(range(8))
    assert number([data[starts[i]+1+k]['read_pair'] for k in range(8)])==probe['before']
    assert number(written)==probe['after'] and probe['before']!=probe['after']
    probe['rails']=written
    result=dict(name=name, period_ps=period, origin_ps=data[0]['time_ps'],samples=len(records),
                training=sum(train),parameters=size,verified_words=size*len(records),
                first8_starts=starts[:8],first8_done=done[:8],interval=interval,latency=latency,
                inference=inference,overlap_cycles=len(overlaps),overlapping_pairs=len(overlaps)//5,
                windows=windows,probe=probe)
    (folder/'measured.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    for name in NAMES:
        print(measure(name,BUILD/name))
