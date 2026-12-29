"""Compile the requested top levels and self-check their captured waveforms."""
import argparse
import concurrent.futures
from pathlib import Path
import re
import subprocess
import tempfile
from cases import NAMES, HERE, BUILD, generate, layout


def simulate(name, base=BUILD, lint=False):
    out=base/name
    rec,probe,words=generate(name,out)
    top='full_train_'+name.replace('-','_')
    rtl=[HERE.parent/'rtl'/f'{m}.v' for m in ('c_digit','c_weight','c_dot','c_layer')]
    rtl.extend([HERE/'rtl'/'c_train10.v', HERE/'rtl'/(top+'.v')])
    if lint:
        subprocess.run(['verilator','--lint-only','--top-module',top,*rtl],check=True,cwd=out)
    with tempfile.TemporaryDirectory() as work:
        image=Path(work)/'sim.vvp'
        cmd=['iverilog','-g2005','-s','c_train10_tb','-DNET_'+name.replace('-','_'),
             '-o',image,*rtl,HERE/'tb'/'c_train10_tb.v']
        subprocess.run(cmd,cwd=out,check=True)
        job=subprocess.run(['vvp',image,f'+words={words}',f'+count={len(rec)}',
                            f"+tap={probe['index']}"],cwd=out,text=True,
                           stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (out/'run.log').write_text(job.stdout)
        passed=re.search(r'PASS samples=(\d+) train=(\d+) snapshots=(\d+) overlap=(\d+) fresh_digits=(\d+)',job.stdout)
        if job.returncode or not passed or 'FAIL' in job.stdout:
            raise RuntimeError(name+'\n'+job.stdout[-1700:])
        totals=list(map(int,passed.groups()))
        assert totals[:3]==[len(rec),sum(r['train'] for r in rec),len(rec)*layout(name)[1]]
        print(name,passed[0],flush=True)
    return totals


def check(name,base,lint):
    from analyze import measure
    totals=simulate(name,base,lint)
    data=measure(name,base/name)
    assert totals[3]==data['overlap_cycles']
    print(name,'verified',data['interval'],'clocks per training input',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=BUILD)
    parser.add_argument('--lint',action='store_true')
    parser.add_argument('--name',choices=NAMES)
    args=parser.parse_args()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        tasks=[pool.submit(check,name,args.out.resolve(),args.lint) for name in ([args.name] if args.name else NAMES)]
        for task in tasks:
            task.result()
