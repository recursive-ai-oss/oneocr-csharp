import sys
from pathlib import Path
from collections import defaultdict
# usage: probe_an.py DIR...  (each holds <set>/scan.tsv, possibly nested)
rows = []
for d in sys.argv[1:]:
    for scan in Path(d).rglob('scan.tsv'):
        pages = {}
        cur = defaultdict(lambda: {'page': None, 'probe': [], 'kept': []})
        seen = set()
        for l in open(scan):
            f = l.rstrip('\n').split('\t')
            pid, kind = f[0], f[1]
            if kind == 'page':
                if pid in seen:
                    cur[pid]['second'] = True
                seen.add(pid)
                if not cur[pid].get('second') and cur[pid]['page'] is None:
                    cur[pid]['page'] = [int(x) for x in f[2:9]]
            elif cur[pid].get('second'):
                continue
            elif kind == 'probe':
                cur[pid]['probe'].append((float(f[2]), float(f[3]), int(f[4])))
            elif kind == 'kept':
                cur[pid]['kept'].append((float(f[6]), float(f[7]), float(f[8])))
        for pid, c in cur.items():
            p = c['page']
            if not p:
                continue
            lines, wide, tall = p[2], p[3], p[4]
            strict = lines <= 60 and wide <= 2 and tall <= 2
            relaxed = (not strict) and lines <= 110 and wide <= 12 and tall <= 2
            if not relaxed:
                continue
            pos = any(k[2] >= 0.01 for k in c['kept'])
            rows.append((str(scan.parent.name), pid, pos, c['probe']))
import collections
by = collections.defaultdict(list)
for s, pid, pos, pr in rows:
    kind = 'photo' if s.startswith(('realdev', 'yandex')) else 'doc'
    by[(kind, pos)].append((s, pid, pr))
for k, v in sorted(by.items()):
    print(k, len(v))
    # signal candidates
    for name, fn in [('any display region', lambda pr: len(pr) > 0),
                     ('region score>=0.5', lambda pr: any(r[0] >= 0.5 for r in pr)),
                     ('region area>=0.01', lambda pr: any(r[1] >= 0.01 for r in pr)),
                     ('line in region', lambda pr: any(r[2] >= 1 for r in pr)),
                     ('line in region & area>=.01', lambda pr: any(r[2] >= 1 and r[1] >= 0.01 for r in pr)),
                     ('area>=.02 & line', lambda pr: any(r[2] >= 1 and r[1] >= 0.02 for r in pr))]:
        print('   ', name, sum(1 for s, pid, pr in v if fn(pr)))
