# amdgpu_isa_gfx900 — a derived machine-readable ISA spec for GCN 5 (Vega 10)

AMD publishes machine-readable ISA XML for **RDNA 1–4 and CDNA 1–4**. It does not
publish one for GCN 5 — gfx900 (Vega 10) or gfx906 (Vega 20). Requests for it are
open on [GPUOpen-Tools/isa_spec_manager#12](https://github.com/GPUOpen-Tools/isa_spec_manager/issues/12)
and the answer so far is "our focus is naturally on the latest GPU architectures".

This repository is a **derived** substitute, built so that tooling which consumes
AMD's XML schema (IsaDecoder-style parsers, compilers that generate descriptor
tables from ISA facts) has something to consume for Vega 10.

## What it is, precisely

`amdgpu_isa_gfx900.xml` — 1,087 instructions / 2,326 encodings, in AMD's schema.

It is **not vendor-authored and carries no AMD authority.** The encoding facts are
taken from `llvm-mc`, which is the assembler ROCm and Mesa actually compile Vega
code with, and every record is checked against it. The provenance of each record is
annotated in its `<Description>`:

| class | count | meaning |
| --- | --- | --- |
| `IDENTICAL` | 2,323 | assembles byte-for-byte the same on `-mcpu=gfx908` and `-mcpu=gfx900` |
| `TARGET_ONLY` | 3 | exists on gfx900 but was dropped from gfx908 (`v_mad_mix_*`); accepted only because the opcode extracted from the gfx900 bytes equals the opcode the record declares |
| `ABSENT` | 40 | gfx900 rejects it — listed in `COVERAGE.txt`, not silently omitted |
| `UNSYNTHESISABLE` | 104 | could not build valid assembly text to verify against; **excluded rather than guessed** |

Nothing in this file was invented. If the oracle did not produce bytes, the record
was not shipped.

## Method

Vega 10 is the direct ancestor of CDNA 1, and both are gfx9-family, so most
encodings are shared. The deriver:

1. parses AMD's published CDNA1 XML (gfx908) into per-encoding records;
2. renders each record's operands into canonical assembly text;
3. assembles that text for **both** gfx908 and gfx900 with `llvm-mc`;
4. classifies as above and emits only what the oracle confirmed.

```bash
# fetch AMD's published CDNA1 spec
curl -LO https://gpuopen.com/download/AMD_GPU_MR_ISA_XML_2026_03_05.zip
unzip AMD_GPU_MR_ISA_XML_2026_03_05.zip amdgpu_isa_cdna1.xml

python3 derive_gfx900_isa.py \
  --cdna1 amdgpu_isa_cdna1.xml \
  --out amdgpu_isa_gfx900.xml \
  --cache mc_cache.json --jobs 16 \
  --report COVERAGE.txt
```

Requires `llvm-mc` with the AMDGPU target. The run is ~5,000 assembler invocations
and caches them.

## Coverage against a real consumer

The immediate motivation was a compiler that needs ~337 instruction names. Of those:

- **172 exist on gfx900** — all 172 are present and verified here.
- **165 do not exist on gfx900 at all** (RDNA/CDNA2+ names) — correctly absent.

There is no missing instruction among the ones Vega actually has.

## Independent validation against real AMD code

Assembling text with `llvm-mc` proves the spec agrees with an assembler. It does
not prove it describes code anyone actually shipped. So the spec was checked
against **AMD's own production gfx900 kernels** — the rocBLAS/Tensile code
objects in `/opt/rocm/lib/rocblas/library/`, compiled by AMD's toolchain and
deployed on Vega hardware — using `llvm-objdump` as an independent decoder:

```
files disassembled: 71
instructions:       2,187,439
distinct mnemonics: 176
covered by spec:    176/176 (100.0%)
not described:      0 (0.000% of all)
```

Every distinct instruction in 2.18 million instructions of shipped code is
described by this spec. `VALIDATION.txt` holds the run.

That check found one real hole on its first pass — `v_writelane_b32`, 50 times in
real code, was missing because the derivation had rendered it with two scalar
sources, which gfx9's constant-bus rule forbids. The deriver now models that rule,
and the omission is fixed rather than explained.

```bash
python3 check_against_disassembly.py amdgpu_isa_gfx900.xml \
  /opt/rocm/lib/rocblas/library/*gfx900*.hsaco
```

## Consumed by a real importer

Being well-formed is not the same as being usable. The file was fed to the ISA-XML
importer of a real compiler that consumes this schema (ROCm/hrx-system's
`parse_amdgpu_isa_xml_paths_for_instructions`):

```
requested: 1088 instruction names
parsed:    1088 instructions
operands:  7979
```

Every instruction and every operand was extracted. `importer_check.py` reproduces
it from a checkout of that project.

## Reproducing / verifying

Byte-level check of any record:

```bash
echo 'v_add_f32_e32 v0, v1, v2' | llvm-mc -arch=amdgpu -mcpu=gfx900 --show-encoding
```

Every shipped record was validated this way; the derivation script is the full
record of how.

## Caveats, stated plainly

- **Not an AMD document.** Do not cite it as one. It is a derivation whose only
  authority is `llvm-mc`.
- **Semantic fields are inherited.** `DataFormatName`, `Description` and operand
  roles come from CDNA1. For instructions present on both, that is sound; where
  semantics differ between Vega 10 and CDNA 1, this file would inherit the CDNA 1
  wording. Bit-level encodings are verified; prose is not.
- **gfx906 is not covered.** The same deriver should apply to gfx906 with
  `--cpu` changes, but that has not been done or verified here.
- `UNSYNTHESISABLE` records are genuinely missing. They are listed in
  `COVERAGE.txt` so nothing looks complete that is not.

## Licence and provenance

AMD's machine-readable ISA specifications are published by AMD on GPUOpen. This
file is derived from `amdgpu_isa_cdna1.xml` and should be read as a derived work
subject to AMD's terms for that material. The deriver is provided as-is for
reproduction.
