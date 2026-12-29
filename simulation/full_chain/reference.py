"""Independent, whole-integer reference for 30-30-10-2, in units of 1/128."""
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
LAYERS = [(0, 30, 30), (930, 30, 10), (1240, 10, 2)]
COUNT = 1262


def unpack(word, count):
    bits = int(word, 16)
    return [((bits >> (9*i)) + 256) % 512 - 256 for i in range(count)]


def pack(values):
    return sum((x & 511) << (9*i) for i, x in enumerate(values))


def rounded(n, scale):
    # Round half away from zero, then saturate.
    mag = min(128, (abs(n) + scale//2) // scale)
    return mag if n >= 0 else -mag


def step(params, features, label, training, layers=LAYERS):
    acts, gates, raw = [features], [], []
    for off, n, m in layers:
        dots = [128*params[off + n*m + r] +
                sum(a*b for a, b in zip(acts[-1], params[off+r*n:off+(r+1)*n]))
                for r in range(m)]
        gates.append([0 < x < 16384 for x in dots])
        raw.append(dots)
        acts.append([max(0, rounded(x, 128)) for x in dots])
    scores = acts[-1]
    updated = list(params)
    if training:
        error = [128*((label >> i) & 1)-x for i, x in enumerate(scores)]
        for layer in reversed(range(len(layers))):
            off, n, m = layers[layer]
            d = [v if g else 0 for v, g in zip(error, gates[layer])]
            error = [rounded(sum(d[r]*params[off+r*n+c] for r in range(m)), 128)
                     for c in range(n)]
            for r in range(m):
                for c, a in enumerate(acts[layer] + [128]):
                    j = off+r*n+c if c < n else off+n*m+r
                    updated[j] = rounded(512*params[j]+d[r]*a, 512)
    return scores, updated, raw[-1]


def base():
    lines = (HERE/'samples.txt').read_text().strip().splitlines()
    count, p = lines[0].split()
    assert int(count) == len(lines)-1
    examples = []
    for line in lines[1:]:
        train, _, _, x, target = line.split()
        examples.append((int(train), unpack(x, 30), int(target, 16), 0))
    return unpack(p, COUNT), examples


def cases():
    initial, samples = base()
    yield initial, samples
    # Exact boundaries, and one Q14 unit on either side. Scores round to
    # identical values but derivatives (and hence the updates) must differ.
    for dist in [0, 1, -1]:
        w = [0]*COUNT
        w[0] = w[930] = 128
        w[1240], w[1250], w[1261] = dist, -dist, 128
        yield w, [(1, [1]+[0]*29, 1, 0), (0, [1]+[0]*29, 0, 0)]
    # Fully active layers with cancelling products. Bipolar backward errors
    # and an outward update on weights already at the two saturation limits.
    p = [0]*COUNT
    for off, n, m in LAYERS:
        for row in range(m):
            for col in range(n):
                p[off+row*n+col] = (-1 if (row+col)%2 else 1)*128
            p[off+n*m+row] = 64
    yield p, [(1, [128]*30, 1, 0), (1, [-128]*30, 2, 0),
              (1, [0]*30, 1, 0), (0, [128]*30, 0, 0)]
    rng = random.Random(20261225)
    for width in (128, 16):
        p = [rng.randint(-width, width) for _ in range(COUNT)]
        p[900:930] = [24]*30
        p[1230:1240] = [26]*10
        p[1260:] = [50, 50]
        tests = []
        for i in range(18):
            train = int(i % 7 != 5)
            x = [rng.randint(-128, 128) if i > 1 else (128 if (j+i)%2 else -128)
                 for j in range(30)]
            tests.append((train, x, (1 << (i%2)) if train else 0, 65 if i == 9 else 0))
        yield p, tests


def generate(folder):
    snapshots, commands, raw_scores = [], [], []
    count = training = 0
    for p, samples in cases():
        commands.append(f"2 {len(snapshots)} 0 0 0 0 0")
        snapshots.append(p)
        for train, features, target, gap in samples:
            scores, updated, raw = step(p, features, target, train)
            if count in [8, 10, 12]:
                raw_scores.append(raw)
            commands.append(f"{train} {len(snapshots)} {pack(features):x} {target:x} "
                            f"{pack(scores):x} {gap} {int(0 < raw[0] < 16384) + 2*int(0 < raw[1] < 16384)}")
            snapshots.append(updated)
            p = updated
            count += 1
            training += train
    assert raw_scores == [[0, 16384], [1, 16383], [-1, 16385]]
    (folder/'commands.txt').write_text('\n'.join(commands)+'\n')
    (folder/'expected.hex').write_text(''.join(f"{x & 511:03x}\n" for s in snapshots for x in s))
    return count, training, len(snapshots)*COUNT


if __name__ == '__main__':
    print(generate(Path.cwd()))
