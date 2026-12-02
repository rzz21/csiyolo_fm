"""Disk-backed records; only numeric byte offsets and a bounded SQLite cache live in RAM."""
import json
import sqlite3
from array import array
from pathlib import Path


class JsonRows:
    def __init__(self, path):
        self.path = Path(path)
        self.offsets = array('Q')
        with self.path.open('rb') as f:
            while True:
                offset = f.tell()
                if not f.readline(): break
                self.offsets.append(offset)
        self.stream = self.path.open('rb')
    def __len__(self): return len(self.offsets)
    def __getitem__(self, index):
        self.stream.seek(self.offsets[int(index)])
        return json.loads(self.stream.readline())
    def __iter__(self):
        for i in range(len(self)): yield self[i]
    def close(self): self.stream.close()


class DiskLabels:
    def __init__(self, path):
        self.db = sqlite3.connect(str(path))
        self.db.execute('PRAGMA cache_size=-8192')
        self.db.execute('CREATE TABLE IF NOT EXISTS labels (id TEXT PRIMARY KEY, value TEXT)')
        self.pending = 0
    def __contains__(self, key):
        return self.db.execute('SELECT 1 FROM labels WHERE id=?',(key,)).fetchone() is not None
    def __getitem__(self, key):
        return json.loads(self.db.execute('SELECT value FROM labels WHERE id=?',(key,)).fetchone()[0])
    def __setitem__(self, key, value):
        self.db.execute('INSERT OR REPLACE INTO labels VALUES (?,?)',(key,json.dumps(value,allow_nan=False)))
        self.pending += 1
        if self.pending >= 512: self.flush()
    def flush(self): self.db.commit(); self.pending=0
    def close(self): self.flush(); self.db.close()
