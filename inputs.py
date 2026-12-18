"""The fixed release, its fingerprints and the restricted input reader (Linux)."""
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha1, sha256
from pathlib import Path
import json
import os
import re
import stat
import subprocess

HERE = Path(__file__).resolve().parent
REV = '1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc'
SOURCE = 'omniscale-ai/cascade-hunters'
STORE = 'datasets--omniscale-ai--cascade-hunters'
ROOT = 'https://huggingface.co/'
LEAVES = ('bias.npy', 'gate.npy', 'didv.npy')
PINS_SHA = '4b3ac61b17a818f797c5020590b3f0d28aa18563e8f3fa768ec7898927bab9b5'
DIR = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(x):
    return sha256(x).hexdigest()


def ledger(data):
    return digest((json.dumps(data, sort_keys=True, indent=1) + '\n').encode())


def pins():
    data = (HERE / 'pins.json').read_bytes()
    check(digest(data) == PINS_SHA, 'Changed public reference fingerprints')
    p = json.loads(data)
    check((p['revision'], p['source']) == (REV, SOURCE), 'Unexpected source')
    for f, h in p['locks'].items():
        check(digest((HERE / f).read_bytes()) == h, 'Estimator changed: ' + f)
    return p


def check_ids(names, ref):
    check(len(set(names)) == len(names) == ref['n'], 'Count or duplicate')
    check(all(re.fullmatch(r'pe_[0-9]{4}', t) for t in names), 'Malformed ID')
    check(digest(('\n'.join(sorted(names)) + '\n').encode('ascii')) == ref['ids'],
          'Incorrect split or obsolete release')


def authenticate(b, record):
    size, h = record
    check(0 < size == len(b) <= 3000000, 'Object length mismatch')
    tag = digest(b) if len(h) == 64 else sha1(f'blob {size}\0'.encode() + b).hexdigest()
    check(tag == h, 'Content mismatch')


def absolute(name):
    q = Path(name).absolute()
    check('..' not in q.parts, 'Pass a normalized path without ".."')
    return q


@contextmanager
def directory(q):
    """Walk every parent without following links. Keep only the last descriptor."""
    q = absolute(q)
    fd = os.open('/', DIR)
    try:
        for part in q.parts[1:]:
            p = os.open(part, DIR, dir_fd=fd)
            os.close(fd)
            fd = p
        yield fd
    finally:
        os.close(fd)


def regular(at, name):
    """Read the very same opened regular file, including its bounded length."""
    info = os.stat(name, dir_fd=at, follow_symlinks=False)
    check(stat.S_ISREG(info.st_mode) and info.st_size <= 3000000, 'Not a small regular file')
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=at)
    with os.fdopen(fd, 'rb') as f:
        actual = os.fstat(fd)
        check(stat.S_ISREG(actual.st_mode) and os.path.samestat(info, actual), 'File changed')
        b = f.read(3000001)
        check(0 < len(b) == actual.st_size <= 3000000, 'Invalid object length')
        return b


def hf_root(root):
    return (root.name == REV and root.parent.name == 'snapshots'
            and root.parent.parent.name == STORE)


def read(root, rel, record=None):
    """Accept an ordinary file or exactly the HF client's same-repository blob link."""
    root = absolute(root)
    rel = Path(rel)
    check(not rel.is_absolute() and '..' not in rel.parts, 'Unsafe relative name')
    p = root / rel
    with directory(p.parent) as fd:
        kind = os.stat(p.name, dir_fd=fd, follow_symlinks=False).st_mode
        if stat.S_ISLNK(kind):
            check(hf_root(root), 'File link outside the pinned snapshot')
            target = os.readlink(p.name, dir_fd=fd)
            tag = Path(target).name
            check(re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}', tag), 'Malformed blob name')
            if record is not None:
                check(record[1] == tag, 'Wrong blob')
            else:
                check(len(tag) == 64, 'Expected a SHA-256 signal object')
            store = root.parent.parent / 'blobs'
            check(target == os.path.relpath(store / tag, p.parent), 'Noncanonical blob link')
            with directory(store) as blobs:
                data = regular(blobs, tag)
            authenticate(data, (len(data), tag))
        else:
            data = regular(fd, p.name)
    if record is not None:
        authenticate(data, record)
    return data


def fetch(url, limit):
    check(url.startswith(ROOT), 'Unexpected URL')
    r = subprocess.run(['curl', '-q', '--proto', '=https', '--proto-redir', '=https',
                        '-fsSL', '--connect-timeout', '20', '--max-time', '100',
                        '--max-filesize', str(limit), '--retry', '3', '--retry-delay', '2',
                        url], check=True, capture_output=True)
    check(len(r.stdout) <= limit, 'Oversized reply')
    return r.stdout


def remote(split, p):
    response = json.loads(fetch(ROOT + 'api/datasets/' + SOURCE + '/revision/' + REV
                                + '?blobs=true', 6000000))
    check((response['id'], response['sha']) == (SOURCE, REV), 'Incorrect revision')
    rx = re.compile(r'pseudo/' + split + r'/pe_[0-9]{4}/(bias|gate|didv)\.npy')
    items = [r for r in response['siblings'] if rx.fullmatch(r['rfilename'])]
    records = {r['rfilename']: [r['size'], r['lfs']['sha256']] for r in items}
    check(len(items) == len(records) == 3 * p[split]['n']
          and ledger(records) == p[split]['ledger'], 'Unexpected signal manifest')
    return records


def retrieve(root, records, workers):
    """Download only pinned records. Refuse conflicts or links in the download tree."""
    root = absolute(root)
    check(not hf_root(root), 'Use a separate plain directory for downloads')
    # Create one directory at a time, never through an existing symlink.
    with directory(Path('/')) as top:
        new = os.dup(top)
        try:
            for part in root.parts[1:]:
                try:
                    os.mkdir(part, mode=0o700, dir_fd=new)
                except FileExistsError:
                    pass
                nxt = os.open(part, DIR, dir_fd=new)
                os.close(new)
                new = nxt
        finally:
            os.close(new)
    groups = defaultdict(list)
    for k, rec in sorted(records.items()):
        groups[tuple(rec)].append(k)

    def one(item):
        record, paths = item
        content = None
        for rel in paths:
            leaf = Path(rel)
            with directory(root) as top:
                fd = os.dup(top)
                try:
                    for part in leaf.parts[:-1]:
                        try:
                            os.mkdir(part, mode=0o700, dir_fd=fd)
                        except FileExistsError:
                            pass
                        nxt = os.open(part, DIR, dir_fd=fd)
                        os.close(fd)
                        fd = nxt
                    try:
                        b = regular(fd, leaf.name)
                        authenticate(b, record)
                        content = b
                    except FileNotFoundError:
                        if content is None:
                            url = ROOT + 'datasets/' + SOURCE + '/resolve/' + REV + '/' + rel
                            content = fetch(url, record[0])
                            authenticate(content, record)
                        h = os.open(leaf.name, os.O_WRONLY | os.O_EXCL | os.O_CREAT |
                                    os.O_NOFOLLOW, mode=0o600, dir_fd=fd)
                        with os.fdopen(h, 'wb') as stream:
                            stream.write(content)
                finally:
                    os.close(fd)
        return len(paths)

    with ThreadPoolExecutor(workers) as pool:
        check(sum(pool.map(one, groups.items())) == len(records), 'Missing objects')


def signals(root, split, p):
    """Hash all arrays as raw bytes. Only deserialize after the full ledger matches."""
    parent = 'pseudo/' + split
    with directory(root / parent) as fd:
        ids = sorted(n for n in os.listdir(fd)
                     if stat.S_ISDIR(os.stat(n, dir_fd=fd, follow_symlinks=False).st_mode))
        check(not any(stat.S_ISLNK(os.stat(n, dir_fd=fd, follow_symlinks=False).st_mode)
                      for n in os.listdir(fd) if n.startswith('pe_')), 'Linked case folder')
    check_ids(ids, p[split])
    blobs = []
    observed = {}
    for case in ids:
        row = []
        for f in LEAVES:
            rel = f'{parent}/{case}/{f}'
            b = read(root, rel)
            observed[rel] = [len(b), digest(b)]
            row.append(b)
        blobs.append(row)
    check(ledger(observed) == p[split]['ledger'], 'Split signal fingerprints differ')
    return ids, blobs
