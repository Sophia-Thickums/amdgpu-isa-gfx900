#!/usr/bin/env python3
"""Prove the derived spec is consumable by the real consumer.

Feeding it to llvm-mc proves it agrees with an assembler; feeding it to a real
ISA-XML importer proves it is usable. This runs Loom's (ROCm/hrx-system)
parser -- the thing that would actually read an AMD spec -- over the derived
file and reports what it got out.

Run from a checkout of ROCm/hrx-system:
    python3 importer_check.py /path/to/amdgpu_isa_gfx900.xml
"""
import sys, xml.etree.ElementTree as ET
sys.path.insert(0, 'loom/py')
from loom.target.arch.amdgpu.isa_xml import parse_amdgpu_isa_xml_paths_for_instructions

def main(path):
    names = sorted({(i.findtext('InstructionName') or '').strip()
                    for i in ET.parse(path).getroot().findall('.//Instruction')} - {''})
    specs = parse_amdgpu_isa_xml_paths_for_instructions({'gfx900': path}, {'gfx900': names})
    spec = specs['gfx900']
    ins = getattr(spec, 'instructions', []) or []
    print(f'importer accepted the file')
    print(f'  requested: {len(names)} instruction names')
    print(f'  parsed:    {len(ins)} instructions')
    ops = 0
    for i in ins:
        for e in (getattr(i, 'encodings', []) or []):
            ops += len(getattr(e, 'operands', []) or [])
    print(f'  operands:  {ops}')
    return 0 if len(ins) == len(names) else 1

if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1]))
