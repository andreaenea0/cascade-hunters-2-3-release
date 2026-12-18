"""Tiny tests with invented bytes and table rows. No external files or internet."""
import io
import os
from pathlib import Path
import tempfile
import unittest
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import inputs as f
import run


class Cases(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.top = Path(tmp.name)
        self.repo = self.top / f.STORE
        self.root = self.repo / 'snapshots' / f.REV
        self.file = Path('pseudo/test/pe_0011/bias.npy')
        self.p = self.root / self.file
        self.p.parent.mkdir(parents=True)
        self.data = b'dummy signed object'
        self.tag = f.digest(self.data)
        self.blob = self.repo / 'blobs' / self.tag
        self.blob.parent.mkdir()
        self.blob.write_bytes(self.data)
        self.record = (len(self.data), self.tag)
        self.target = os.path.relpath(self.blob, self.p.parent)

    def rejected(self):
        with self.assertRaises((ValueError, OSError)):
            f.read(self.root, self.file, self.record)

    def test_allowed(self):
        self.p.write_bytes(self.data)
        self.assertEqual(f.read(self.root, self.file, self.record), self.data)
        self.p.unlink()
        self.p.symlink_to(self.target)
        self.assertEqual(f.read(self.root, self.file, self.record), self.data)
        self.assertEqual(f.read(self.root, self.file), self.data)
        self.blob.write_bytes(b'wrong')
        self.rejected()

    def test_file_escapes(self):
        outside = self.top / self.tag
        outside.write_bytes(self.data)
        for q in (self.blob, outside, os.path.relpath(outside, self.p.parent),
                  './' + self.target, self.target + '.bak'):
            self.p.symlink_to(q)
            self.rejected()
            self.p.unlink()

    def test_no_indirect_blobs(self):
        outside = self.top / 'target'
        self.blob.rename(outside)
        self.blob.symlink_to(outside)
        self.p.symlink_to(self.target)
        self.rejected()
        self.blob.unlink()
        os.mkfifo(self.blob)
        self.rejected()

    def test_no_folder_link(self):
        self.p.write_bytes(self.data)
        folder = self.p.parent
        target = self.top / 'case'
        folder.rename(target)
        folder.symlink_to(target)
        self.rejected()

    def test_no_store_link(self):
        self.p.symlink_to(self.target)
        store = self.blob.parent
        target = self.top / 'store'
        store.rename(target)
        store.symlink_to(target)
        self.rejected()

    def test_wrong_snapshot(self):
        self.p.symlink_to(self.target)
        wrong = self.root.with_name('1' * 40)
        self.root.rename(wrong)
        with self.assertRaises(ValueError):
            f.read(wrong, self.file)

    def test_only_selected_identities(self):
        key = 'pe_0011'
        mock = {'test': {'ids': f.digest(b'pe_0011\n'), 'n': 1}}
        data = dict.fromkeys(run.FIELDS[1:], 0.)
        payload = run.encode([key], [data], 'test', mock)
        run.validate(payload, 'test', mock)
        for x in (payload.replace(b'pe_0011', b'pe_0001'), payload + payload.splitlines(True)[1],
                  payload.replace(b'0.0', b'nan', 1), payload.replace(b'0.0', b'inf'),
                  payload.replace(b'0.0', b'-1.0'), payload.replace(b'theta', b'angle'),
                  payload.replace(b'0.0,', b'', 1)):
            with self.assertRaises(ValueError):
                run.validate(x, 'test', mock)

    def test_no_overwrites(self):
        out = self.top / 'results.csv'
        run.persist(out, b'OK')
        run.persist(out, b'OK')
        with self.assertRaises(ValueError):
            run.persist(out, b'New')
        self.assertEqual(out.read_bytes(), b'OK')
        link = self.top / 'linked.csv'
        link.symlink_to(out)
        with self.assertRaises(ValueError):
            run.persist(link, b'OK')

    def test_no_download_through_parent(self):
        target = self.top / 'target'
        target.mkdir()
        link = self.top / 'alias'
        link.symlink_to(target)
        with self.assertRaises((ValueError, OSError)):
            f.retrieve(link / 'child', {}, 1)
        self.assertFalse((target / 'child').exists())

    def test_locks(self):
        self.assertEqual(len(f.pins()['theory']), 87)


if __name__ == '__main__':
    unittest.main()
