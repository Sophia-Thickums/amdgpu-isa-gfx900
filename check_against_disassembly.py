#!/usr/bin/env python3
"""Check the derived gfx900 spec against real AMD-compiled kernels.

Asks one question, per distinct instruction that appears in shipped .hsaco code:
is that instruction described by the derived spec?

Uses llvm-objdump for the disassembly (an independent decoder) and the spec only
as a membership list, so this does not inherit the spec's own assumptions.
"""
import re, subprocess, sys, xml.etree.ElementTree as ET
from collections import Counter

def spec_names(path):
    root = ET.parse(path).getroot()
    names = set()
    for ins in root.findall('.//Instruction'):
        n = (ins.findtext('InstructionName') or '').strip().lower()
        if n:
            names.add(n)
    return names

def norm(m):
    """Map a disassembled mnemonic onto the spec's naming."""
    m = m.lower()
    m = m.rstrip(':')
    # assembler suffixes that the XML does not carry
    m = re.sub(r'_(e32|e64|sdwa|dpp)$', '', m)
    return m

def mnemonics(obj):
    p = subprocess.run(['llvm-objdump','-d','--mcpu=gfx900',obj],
                       capture_output=True, text=True)
    out = []
    for line in p.stdout.splitlines():
        mm = re.match(r'\s+([a-z][a-z0-9_]+)\s', line)
        if mm:
            out.append(mm.group(1))
    return out, p.stderr

def main():
    spec = spec_names(sys.argv[1])
    print(f'spec instruction names: {len(spec)}')
    total = Counter(); missing = Counter(); files = 0
    for obj in sys.argv[2:]:
        mns, err = mnemonics(obj)
        if not mns:
            print(f'  {obj}: no disassembly ({err.strip()[:80]})'); continue
        files += 1
        for m in mns:
            n = norm(m)
            total[m] += 1
            if n not in spec:
                missing[n] += 1
    n_instr = sum(total.values())
    print(f'files disassembled: {files}')
    print(f'instructions: {n_instr}')
    print(f'distinct mnemonics: {len(total)}')
    print(f'covered by spec: {len(total)-len(missing)}/{len(total)}'
          f' ({100.0*(len(total)-len(missing))/max(1,len(total)):.1f}% of distinct)')
    n_missing = sum(missing.values())
    print(f'instructions not described: {n_missing}'
          f' ({100.0*n_missing/max(1,n_instr):.3f}% of all)')
    if missing:
        print('\nnot in the spec:')
        for m, c in missing.most_common(30):
            print(f'   {m:28} x{c}')

if __name__ == '__main__':
    main()
