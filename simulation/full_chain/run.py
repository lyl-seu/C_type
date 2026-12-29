"""Run using python3 -B simulation/full_chain/run.py from the repository."""
from pathlib import Path
import argparse
import subprocess
import tempfile
import re
import reference
import waveform

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parents[1]/'build'/'full_chain'


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    count, training, words = reference.generate(out)
    rtl = list(sorted((HERE/'rtl').glob('*.v')))
    tb = HERE/'tb'/'full_train_tb.v'
    with tempfile.TemporaryDirectory() as work:
        image = Path(work)/'c.vvp'
        subprocess.run(['iverilog', '-g2005', '-s', 'full_train_tb', '-o', image, *rtl, tb],
                       check=True, cwd=out)
        with (out/'run.log').open('w', encoding='utf8') as log:
            cmd = ['vvp', image, f'+words={words}', f'+count={count}']
            proc = subprocess.Popen(cmd, cwd=out, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
            lines = []
            for line in proc.stdout:
                log.write(line)
                log.flush()
                print(line, end='', flush=True)
                lines.append(line)
            if proc.wait() or not any(line.startswith(f'PASS samples={count} train={training} ') for line in lines):
                raise SystemExit('C simulation failed')
    starts = [int(t) for t in re.findall(r'START sample=\d+ cycle=(\d+)', ''.join(lines))]
    assert len(starts) == 8 and all(b-a == 54 for a, b in zip(starts[:6],starts[1:7])), starts
    _, _, measured = waveform.analyze(out)
    assert (measured['samples'], measured['training']) == (count, training)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=DEFAULT)
    run(parser.parse_args().out.resolve())
