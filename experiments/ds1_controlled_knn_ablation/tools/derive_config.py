#!/usr/bin/env python
"""Write a copy of a config with KEY VALUE overrides (used for smoke tests; the full runs use the canonical files).
  python tools/derive_config.py <in.yaml> <out.yaml> KEY VALUE [KEY VALUE ...]"""
import sys
import yaml

src, dst, kv = sys.argv[1], sys.argv[2], sys.argv[3:]
assert len(kv) % 2 == 0, 'KEY VALUE pairs expected'
cfg = yaml.safe_load(open(src))
for k, v in zip(kv[0::2], kv[1::2]):
    node = cfg
    parts = k.split('.')
    for p in parts[:-1]:
        node = node[p]
    assert parts[-1] in node, 'unknown key %s' % k
    old = node[parts[-1]]
    node[parts[-1]] = yaml.safe_load(v) if not isinstance(old, str) else v
yaml.safe_dump(cfg, open(dst, 'w'), sort_keys=True)
print('wrote', dst)
