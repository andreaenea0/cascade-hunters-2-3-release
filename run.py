"""Replay the frozen Cascade Hunters predictor on a pinned split."""
import argparse
import csv
import io
import math
import os
from pathlib import Path
import sys
import tempfile

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[variable] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parent))
import inputs as src

FIELDS = ('id', 'theta', 'eps', 'w0w1', 'theta_sigma', 'eps_sigma', 'w0w1_sigma')


def validate(payload, split, p):
    stream = io.StringIO(payload.decode('ascii'), newline='')
    reader = csv.reader(stream, strict=True)
    src.check(tuple(next(reader)) == FIELDS, 'Invalid CSV header')
    ids = []
    for row in reader:
        src.check(len(row) == len(FIELDS), 'Invalid row width')
        ids.append(row[0])
        values = list(map(float, row[1:]))
        src.check(all(map(math.isfinite, values)), 'Nonfinite estimate')
        src.check(min(values[3:]) >= 0, 'Negative radius')
    src.check_ids(ids, p[split])
    src.check(ids == sorted(ids), 'Unexpected order')


def encode(ids, rows, split, p):
    f = io.StringIO(newline='')
    wr = csv.DictWriter(f, fieldnames=FIELDS)
    wr.writeheader()
    for key, row in zip(ids, rows, strict=True):
        src.check('id' not in row, 'Predictions must be anonymous')
        wr.writerow({'id': key, **{c: row[c] for c in FIELDS[1:]}})
    payload = f.getvalue().encode('ascii')
    validate(payload, split, p)
    return payload


def persist(dst, payload):
    """Refuse concurrent replacement or modification of an existing different file."""
    with src.directory(dst.parent) as parent:
        try:
            fd = os.open(dst.name, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
                         mode=0o600, dir_fd=parent)
        except FileExistsError:
            src.check(src.regular(parent, dst.name) == payload, 'Output conflict')
        else:
            with os.fdopen(fd, 'wb') as f:
                f.write(payload)
        src.check(src.regular(parent, dst.name) == payload, 'Output readback failed')


def predict(root, ipt, split, p):
    import numpy as np
    from confidence import CalibratedPredictor
    ids, blobs = src.signals(root, split, p)
    with tempfile.TemporaryDirectory(prefix='verified-theory-') as name:
        theory = Path(name)
        for k, record in p['theory'].items():
            (theory / Path(k).name).write_bytes(src.read(ipt, k, record))
        model = CalibratedPredictor(theory)
        # No path, ID, level, order, answer or sample metadata reaches the estimator.
        def one(case):
            return model.predict(*(np.load(io.BytesIO(b), allow_pickle=False) for b in case))
        rows = [one(case) for case in blobs]
    return encode(ids, rows, split, p), rows


def dev_check(payload, root, p, fetch, rows):
    """Only invoked after the development predictions have been serialized."""
    k = 'pseudo/dev/answers.csv'
    if fetch:
        src.retrieve(root, {k: p['dev_answers']}, 1)
    truth = src.read(root, k, p['dev_answers'])
    answers = list(csv.DictReader(io.StringIO(truth.decode('utf-8-sig'))))
    obs = {row['id']: row for row in csv.DictReader(io.StringIO(payload.decode()))}
    src.check_ids([a['id'] for a in answers], p['dev'])
    score = 0.
    for lev, weight in [('easy', 1), ('medium', 2), ('hard', 3)]:
        group = [a for a in answers if a['level'] == lev]
        src.check(len(group) == 20, 'Incorrect development balance')
        exact = near = covered = 0
        for a in group:
            y = obs[a['id']]
            delta = [abs(float(a[t])-float(y[t])) for t in FIELDS[1:4]]
            exact += int(max(delta) < 1e-6)
            near += int(delta[0] <= .02+1e-10 and delta[1] <= 1.+1e-10 and delta[2] < 1e-6)
            covered += int(all(x <= 2*float(y[k])+1e-9 for x, k in zip(delta, FIELDS[4:])))
        score += weight * near/len(group)/6
        print(f'{lev}: {exact}/20 exact, {near}/20 near, {covered}/20 within all three radii')
    print(f'DEV weighted near {score:.6f}, nominal fit flags {sum(r["atypical"] for r in rows)}/60')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--fetch', type=Path, help='download to a separate plain cache')
    source.add_argument('--source', type=Path, help='offline dataset root or pinned HF snapshot')
    parser.add_argument('--theory', type=Path, help='optional separate offline root containing theory/ipt')
    parser.add_argument('--split', choices=['dev', 'test'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4, choices=[1, 2, 3, 4])
    parser.add_argument('--score-dev', action='store_true', help='only valid with --split dev')
    args = parser.parse_args()
    if args.score_dev and args.split != 'dev':
        parser.error('Only development answers exist in this workflow.')
    if args.fetch and args.theory:
        parser.error('--theory is for offline use only')
    os.umask(0o077)
    p = src.pins()
    root = src.absolute(args.fetch or args.source)
    ipt = src.absolute(args.theory) if args.theory else root
    dst = src.absolute(args.out)
    for folder in (root, ipt):
        guard = folder.parent.parent if src.hf_root(folder) else folder
        src.check(not dst.is_relative_to(guard), 'Keep the output outside input stores')
    with src.directory(dst.parent):
        pass
    if args.fetch:
        src.retrieve(root, {**p['theory'], **src.remote(args.split, p)}, args.workers)
    payload, rows = predict(root, ipt, args.split, p)
    persist(dst, payload)
    print(args.split, len(rows), 'rows, CSV SHA-256', src.digest(payload))
    if args.score_dev:
        dev_check(payload, root, p, args.fetch is not None, rows)


if __name__ == '__main__':
    main()
