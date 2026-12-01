#!/usr/bin/env python3
"""Regenerates src/p0_op_names.inc (op names for p0_dump) from the P0Op enum in src/p0_ir.h."""
import re, os
root = os.path.join(os.path.dirname(__file__), '..')
s = open(os.path.join(root, 'src/p0_ir.h')).read()
m = re.search(r'typedef enum \{(.*?)\} P0Op;', s, re.S)
body = re.sub(r'/\*.*?\*/', '', m.group(1), flags=re.S)
names = []
for line in body.split('\n'):
    for tok in line.split('//')[0].split(','):
        name = tok.strip().split('=')[0].strip()
        if re.match(r'^P0_[A-Z0-9_]+$', name):
            names.append(name)
out = ['/* Generated from the P0Op enum in p0_ir.h (tools/gen_p0_op_names.py); p0_dump checks the',
       ' * count at compile time, so regenerate it when an op is added. */',
       'static const char *const P0_OP_NAMES[] = {']
out += ['    "%s",' % n[3:] for n in names]
out += ['};', '#define P0_OP_NAME_COUNT %d' % len(names)]
open(os.path.join(root, 'src/p0_op_names.inc'), 'w').write('\n'.join(out) + '\n')
