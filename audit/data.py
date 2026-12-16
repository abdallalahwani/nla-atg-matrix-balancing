"""Optional retrieval of third-party inputs from their public repositories. Verify Git blob IDs."""
import csv
from hashlib import sha1
from pathlib import Path
from urllib.request import urlopen
import sys

with open('sources.csv',newline='') as f:
    for row in csv.DictReader(f):
        path=Path(row['file'])
        if path.is_absolute() or path.parent not in (Path('.'),Path('comp')):
            raise ValueError(path)
        if not row['url'].startswith('https://raw.githubusercontent.com/'):
            raise ValueError(row['url'])
        existed=path.exists()
        if existed:
            content=path.read_bytes()
        elif '--download' in sys.argv:
            with urlopen(row['url'],timeout=120) as res:
                content=res.read()
        else:
            raise FileNotFoundError('Run python data.py --download for optional benchmark inputs')
        digest=sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()
        if digest!=row['git_sha1']:
            raise ValueError('Git blob does not match audit input '+str(path))
        if not existed:
            path.parent.mkdir(exist_ok=True)
            with path.open('xb') as new:
                new.write(content)
        print('Verified',path)
