"""Read-only labels for concurrent workers; the coordinator prepares all records first."""
import json,sqlite3
from pathlib import Path
from .labels import label_spec

class PreparedLabels:
    def __init__(self,data,args):
        self.path=Path(args.cluster_label_dir);self.args=args
        if json.loads((self.path/'manifest.json').read_text())!=json.loads(json.dumps(label_spec(data,args))):
            raise ValueError('Prepared label configuration differs')
        self.db=sqlite3.connect(f'file:{self.path}/labels.sqlite?mode=ro',uri=True)
        self.db.execute('PRAGMA cache_size=-8192');self.rows=self
    def get(self,data,index):
        uid=data.rows[index]['id']
        row=self.db.execute('SELECT value FROM labels WHERE id=?',(uid,)).fetchone()
        if row is None:raise ValueError(f'Missing prepared labels: {uid}')
        return json.loads(row[0])
    def flush(self):pass
    def close(self):self.db.close()
