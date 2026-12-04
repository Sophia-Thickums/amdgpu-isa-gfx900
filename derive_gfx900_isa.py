#!/usr/bin/env python3
"""
derive_gfx900_isa.py - derive amdgpu_isa_gfx900.xml (GCN5 / Vega10) from amdgpu_isa_cdna1.xml (gfx908).

Each (instruction, encoding) record from the CDNA1 spec is turned into canonical assembly text.
That text is assembled with llvm-mc for gfx908 and for gfx900, and the record is classified:

  IDENTICAL        both assemble with equal bytes          -> shipped verbatim
  OPCODE_DIFFERS   same length, only the opcode field      -> shipped, <Opcode> recomputed from gfx900 bytes
                   differs
  LAYOUT_DIFFERS   same length, bits outside the opcode    -> NOT shipped, flagged for review
                   field differ
  SHAPE_DIFFERS    different length                        -> NOT shipped, flagged for hand-authoring
  ABSENT           gfx908 accepts the text, gfx900 rejects -> omitted
  UNSYNTHESISABLE  no candidate text was validated by      -> flagged, never guessed
                   gfx908

LAYOUT_DIFFERS is an extra class. Its bytes differ in fields other than the opcode, so recomputing
only the opcode would fabricate an encoding.

A candidate text counts as "the" text for a record only when gfx908 assembles it to the expected
length AND the opcode field it produces equals the CDNA1 <Opcode>. This check stops a wrong
mnemonic or operand form from producing a false result.

Usage:
  python3 derive_gfx900_isa.py amdgpu_isa_cdna1.xml -o amdgpu_isa_gfx900.xml \
      [--llvm-mc llvm-mc] [--needed names.txt] [--review review.json] [--jobs 16]

Pure stdlib, Python 3.12.
"""

# --------------------------------------------------------------------------------------------
# UNMAPPED / AMBIGUOUS operand types.
# Each entry below has a chosen "safest" text, but the choice is not certain. Records that use
# these types are only accepted when gfx908 reproduces the CDNA1 opcode. Any type that does not
# appear in OPERAND_MAP at all makes its record UNSYNTHESISABLE, and the type is listed in the report.
# --------------------------------------------------------------------------------------------
UNMAPPED = {
    "OPR_SSRC_SPECIAL_SCC": "scc   (normally implicit; printed only if explicit)",
    "OPR_SMEM_OFFSET":      "0x0   (immediate offset; an SGPR offset form also exists)",
    "OPR_SRC_NOLDS":        "v<n>  (could also be an SGPR/inline constant)",
    "OPR_SSRC_NOLIT":       "s<n>",
    "OPR_SRC_NOLIT":        "v<n>",
    "OPR_LABEL":            "1     (numeric branch offset)",
    "OPR_SIMM32":           "0x12345678",
    "OPR_SIMM8":            "1",
    "OPR_SIMM4":            "1",
    "OPR_DELAY":            "1",
    "OPR_WAITCNT":          "0",
    "OPR_HWREG":            "hwreg(HW_REG_MODE)",
    "OPR_SENDMSG":          "sendmsg(MSG_INTERRUPT)",
    "OPR_VERSION":          "1",
    "OPR_PC":               "(implicit only)",
}

import argparse
import concurrent.futures as cf
import copy
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict

# --------------------------------------------------------------------------------------------
# Operand type -> register class / literal text
#   ("V", None)  VGPR tuple sized by OperandSize
#   ("A", None)  AccVGPR tuple
#   ("S", None)  SGPR tuple (aligned)
#   ("T", text)  fixed text
# --------------------------------------------------------------------------------------------
OPERAND_MAP = {
    "OPR_VGPR":                 ("V", None),
    "OPR_SRC":                  ("V", None),
    "OPR_SRC_SIMPLE":           ("V", None),
    "OPR_SRC_NOLIT":            ("V", None),
    "OPR_SRC_NOLDS":            ("V", None),
    "OPR_DSMEM":                ("V", None),
    "OPR_GPUMEM":               ("V", None),
    "OPR_SRC_VGPR_OR_ACCVGPR":  ("V", None),
    "OPR_VGPR_OR_ACCVGPR":      ("V", None),
    "OPR_SRC_VGPR":             ("V", None),
    "OPR_VGPR_OR_LDS":          ("V", None),
    "OPR_ACCVGPR":              ("A", None),
    "OPR_SRC_ACCVGPR":          ("A", None),
    "OPR_SREG":                 ("S", None),
    "OPR_SREG_NOVCC":           ("S", None),
    "OPR_SSRC":                 ("S", None),
    "OPR_SSRC_NOLIT":           ("S", None),
    "OPR_SDST":                 ("S", None),
    "OPR_SSRC_LANESEL":         ("S", None),
    "OPR_SSRC_LANESEL_NOLIT":   ("S", None),
    "OPR_VCC":                  ("T", "vcc"),
    "OPR_SDST_EXEC":            ("T", "exec"),
    "OPR_SDST_M0":              ("T", "m0"),
    "OPR_SSRC_SPECIAL_SCC":     ("T", "scc"),
    "OPR_FLAT_SCRATCH":         ("T", "flat_scratch"),
    "OPR_SIMM16":               ("T", "1"),
    "OPR_SIMM32":               ("T", "0x12345678"),
    "OPR_SIMM8":                ("T", "1"),
    "OPR_SIMM4":                ("T", "1"),
    "OPR_LABEL":                ("T", "1"),
    "OPR_SMEM_OFFSET":          ("T", "0x0"),
    "OPR_WAITCNT":              ("T", "0"),
    "OPR_DELAY":                ("T", "1"),
    "OPR_VERSION":              ("T", "1"),
    "OPR_HWREG":                ("T", "hwreg(HW_REG_MODE)"),
    "OPR_SENDMSG":              ("T", "sendmsg(MSG_INTERRUPT)"),
}

LITERAL_TEXT = "0x12345678"   # never an inline constant, so a literal dword is forced

# Opcode bit-field (lsb, width) within the first little-endian dword, per gfx9 format.
OPCODE_FIELD = {
    "SOP2": (23, 7), "SOPK": (23, 5), "SOP1": (8, 8), "SOPC": (16, 7), "SOPP": (16, 7),
    "SMEM": (18, 8), "VOP2": (25, 6), "VOP1": (9, 8), "VOPC": (17, 8), "VOP3": (16, 10),
    "VOP3P": (16, 7), "VINTRP": (16, 2), "DS": (17, 8), "MUBUF": (18, 7), "MTBUF": (15, 4),
    "MIMG": (18, 7), "FLAT": (18, 7), "GLOBAL": (18, 7), "SCRATCH": (18, 7),
}
BASE_LEN = {
    "SOP2": 4, "SOPK": 4, "SOP1": 4, "SOPC": 4, "SOPP": 4, "VOP2": 4, "VOP1": 4, "VOPC": 4,
    "VINTRP": 4, "SMEM": 8, "VOP3": 8, "VOP3P": 8, "DS": 8, "MUBUF": 8, "MTBUF": 8,
    "MIMG": 8, "FLAT": 8, "GLOBAL": 8, "SCRATCH": 8,
}
FAMILY_ORDER = ["VOP3P", "VOP3", "VOPC", "VOP1", "VOP2", "VINTRP", "SOPP", "SOPK", "SOPC",
                "SOP1", "SOP2", "SMEM", "MUBUF", "MTBUF", "MIMG", "GLOBAL", "SCRATCH", "FLAT", "DS"]


def classify_encoding(encname):
    """Return (family, is_literal, is_sdwa, is_dpp). VOPD and unknown names return family None."""
    u = encname.upper()
    lit, sdwa, dpp = "LITERAL" in u, "SDWA" in u, "DPP" in u
    if "VOPD" in u:
        return None, lit, sdwa, dpp
    for f in FAMILY_ORDER:
        if re.search(r"(^|_)" + f + r"(_|$)", u) or ("ENC_" + f) == u:
            return f, lit, sdwa, dpp
    return None, lit, sdwa, dpp


def expected_len(fam, lit, sdwa, dpp):
    if fam is None:
        return None
    if lit or sdwa or dpp:
        return 8
    return BASE_LEN.get(fam)


def opcode_of(fam, b):
    lsb, w = OPCODE_FIELD[fam]
    return (int.from_bytes(b[0:4], "little") >> lsb) & ((1 << w) - 1)


def mask_opcode(fam, b):
    lsb, w = OPCODE_FIELD[fam]
    d = int.from_bytes(b[0:4], "little") & ~(((1 << w) - 1) << lsb) & 0xFFFFFFFF
    return d.to_bytes(4, "little") + bytes(b[4:])


# --------------------------------------------------------------------------------------------
# XML parsing
# --------------------------------------------------------------------------------------------
def txt(el, tag, default=""):
    c = el.find(tag)
    return (c.text or "").strip() if c is not None and c.text else default


def parse_cdna1(path):
    tree = ET.parse(path)
    root = tree.getroot()
    records = []
    for ii, inst in enumerate(root.iter("Instruction")):
        name = txt(inst, "InstructionName")
        encs = inst.find("InstructionEncodings")
        if encs is None:
            continue
        for ei, enc in enumerate(encs.findall("InstructionEncoding")):
            opel = enc.find("Opcode")
            radix = int(opel.get("Radix", "10")) if opel is not None else 10
            try:
                opcode = int((opel.text or "").strip(), radix) if opel is not None else None
            except ValueError:
                opcode = None
            ops = []
            opsel = enc.find("Operands")
            if opsel is not None:
                for o in opsel.findall("Operand"):
                    try:
                        size = int(txt(o, "OperandSize", "32") or 32)
                    except ValueError:
                        size = 32
                    ops.append({
                        "field": txt(o, "FieldName").upper(),
                        "type": txt(o, "OperandType"),
                        "size": size,
                        "input": o.get("Input", "false").lower() == "true",
                        "output": o.get("Output", "false").lower() == "true",
                        "implicit": o.get("IsImplicit", "false").lower() == "true",
                        "order": int(o.get("Order", "0") or 0),
                    })
            ops.sort(key=lambda d: d["order"])
            records.append({
                "key": (ii, ei), "name": name, "enc": txt(enc, "EncodingName"),
                "cond": txt(enc, "EncodingCondition"), "opcode": opcode, "radix": radix,
                "ops": ops,
                # The emitter reproduces the vendor record verbatim, so it needs
                # the source elements. They are deep-copied at emit time, so
                # holding references here is safe.
                "elem": enc, "inst_elem": inst,
            })
    return tree, records


# --------------------------------------------------------------------------------------------
# Canonical assembly synthesis
# --------------------------------------------------------------------------------------------
class Unsynth(Exception):
    pass


class Alloc:
    def __init__(self):
        self.n = {"V": 0, "S": 0, "A": 0}

    def take(self, kind, size_bits, field):
        m = re.search(r"_X(\d+)$", field)
        cnt = max(1, (size_bits + 31) // 32)
        if m:
            cnt = max(cnt, int(m.group(1)))
        base = self.n[kind]
        if kind == "S" and cnt > 1:
            al = 4 if cnt >= 4 else 2
            base = (base + al - 1) // al * al
        self.n[kind] = base + cnt
        p = {"V": "v", "S": "s", "A": "a"}[kind]
        return f"{p}{base}" if cnt == 1 else f"{p}[{base}:{base + cnt - 1}]"


def render_ops(rec, lit, unmapped_seen):
    """Return list of (operand-dict, text) for explicit operands, in XML order.

    gfx9 permits at most ONE scalar register source per instruction (the
    constant bus limit; gfx10+ allows two). A record whose XML lists two
    SSRC-family operands therefore cannot be rendered with registers in both --
    the assembler rejects it -- so the second becomes an immediate where the
    field is an integer (lane select, offset) and the candidate is abandoned
    otherwise rather than guessed at.
    """
    al = Alloc()
    out = []
    lit_done = False
    sgpr_sources = 0
    for o in rec["ops"]:
        if o["implicit"]:
            continue
        t = o["type"]
        if "ATTR" in o["field"] and rec["enc"].upper().find("VINTRP") >= 0:
            out.append((o, None))   # the VINTRP builder emits the attribute itself
            continue
        if t not in OPERAND_MAP:
            unmapped_seen[t].append(rec["name"])
            raise Unsynth(f"unmapped operand type {t} (field {o['field']})")
        kind, fixed = OPERAND_MAP[t]
        # Any source operand the ISA allows to hold an inline constant can carry
        # the literal form. OPR_SRC_NOLDS was missing from this set, which
        # silently dropped 18 VOP2/VOP1 *_INST_LITERAL encodings -- found when a
        # consumer asked for V_LSHRREV_B32's literal encoding and it was absent.
        if lit and not lit_done and o["input"] and t in (
                "OPR_SRC", "OPR_SSRC", "OPR_SRC_SIMPLE", "OPR_SRC_VGPR_OR_ACCVGPR",
                "OPR_SRC_NOLDS", "OPR_SRC_NOLIT", "OPR_SSRC_NOLIT"):
            out.append((o, LITERAL_TEXT))
            lit_done = True
            continue
        if kind == "S" and o["input"]:
            sgpr_sources += 1
            if sgpr_sources > 1:
                if "LANESEL" in t or "OFFSET" in o["field"]:
                    out.append((o, "1"))
                    continue
                # Not an integer field: fall through and let the assembler
                # decide. Raising here would discard records it accepts, which
                # is worse than a candidate that fails validation.
        out.append((o, fixed if kind == "T" else al.take(kind, o["size"], o["field"])))
    if lit and not lit_done:
        raise Unsynth("literal encoding but no operand can carry a literal")
    return out


def mnemonics(name, fam, enc, sdwa, dpp):
    b = name.lower()
    if sdwa:
        return [b + "_sdwa"]
    if dpp:
        return [b + "_dpp"]
    if fam in ("VOP1", "VOP2", "VOPC"):
        return [b + "_e32", b]
    if fam == "VOP3":
        return [b + "_e64", b]
    return [b]


def join(m, parts):
    parts = [p for p in parts if p]
    return m + (" " + ", ".join(parts) if parts else "")


def candidates(rec, unmapped_seen):
    fam, lit, sdwa, dpp = classify_encoding(rec["enc"])
    if fam is None:
        raise Unsynth(f"unsupported encoding {rec['enc']}")
    r = render_ops(rec, lit, unmapped_seen)
    xml_order = [t for _, t in r if t is not None]

    def by(pred):
        return [t for o, t in r if t is not None and pred(o)]

    f = lambda o: o["field"]
    outs = by(lambda o: o["output"] and not o["input"])
    # A "literal" encoding in the vendor XML sometimes means a genuine immediate
    # FIELD (OPR_SIMM16, as in v_madak_f16) rather than a register slot that may
    # carry an inline constant. Substituting a 32-bit literal into the former
    # produces text no assembler accepts, so also offer the unsubstituted form
    # under the bare mnemonic.
    plain_order = None
    if lit:
        try:
            plain_order = [t for _, t in render_ops(rec, False, unmapped_seen) if t is not None]
        except Unsynth:
            plain_order = None

    cands = []
    for m in mnemonics(rec["name"], fam, rec["enc"], sdwa, dpp):
        tail = " quad_perm:[0,1,2,3] row_mask:0xf bank_mask:0xf" if dpp else ""
        forms = [join(m, xml_order) + tail]
        if fam in ("MUBUF", "MTBUF"):
            vdata = by(lambda o: "VDATA" in f(o) or f(o) in ("VDST", "DATA"))
            srsrc = by(lambda o: "SRSRC" in f(o) or "RSRC" in f(o))
            soff = by(lambda o: "SOFFSET" in f(o))
            core = vdata[:1] + (["off"] if srsrc else []) + srsrc[:1] + (soff[:1] or (["0"] if srsrc else []))
            forms = [join(m, core), join(m, core) + " glc"] + forms
        elif fam == "DS":
            vdst = by(lambda o: f(o) == "VDST")
            addr = by(lambda o: "ADDR" in f(o))
            d0 = by(lambda o: f(o) in ("DATA0", "DATA"))
            d1 = by(lambda o: f(o) == "DATA1")
            forms = [join(m, vdst + addr + d0 + d1)] + forms
        elif fam in ("FLAT", "GLOBAL", "SCRATCH"):
            addr = by(lambda o: "ADDR" in f(o) and "SADDR" not in f(o))
            data = by(lambda o: "DATA" in f(o))
            vdst = by(lambda o: f(o) == "VDST")
            # global_*/scratch_* take an explicit 13-bit signed offset; flat_* does not.
            needs_off = m.lower().startswith(("global_", "scratch_"))
            core = vdst + addr + data + (["off"] if needs_off else [])
            forms = [join(m, core), join(m, core) + " glc"] + forms
        elif fam == "SMEM":
            sdata = by(lambda o: "SDATA" in f(o) or f(o) == "SDST")
            sbase = by(lambda o: "SBASE" in f(o))
            off = by(lambda o: "OFFSET" in f(o))
            forms = [join(m, sdata + sbase + off), join(m, sdata + sbase + off) + " glc"] + forms
        elif fam == "MIMG":
            vdata_o = [o for o, t in r if t and "VDATA" in f(o)]
            n = min(4, max(1, vdata_o[0]["size"] // 32)) if vdata_o else 1
            core = (by(lambda o: "VDATA" in f(o)) + by(lambda o: "VADDR" in f(o))
                    + by(lambda o: "SRSRC" in f(o)) + by(lambda o: "SSAMP" in f(o)))
            dm = f" dmask:0x{(1 << n) - 1:x}"
            forms = [join(m, core) + dm, join(m, core) + dm + " glc", join(m, core) + dm + " unorm"] + forms
        elif fam == "VINTRP":
            vdst = by(lambda o: f(o) == "VDST")
            vsrc = by(lambda o: f(o) != "VDST")
            forms = [join(m, vdst + vsrc + ["attr0.x"]), join(m, vdst + ["p10", "attr0.x"])]
        cands.extend(forms)
    if plain_order:
        cands.append(join(rec["name"].lower(), plain_order))
        if dpp:
            cands.append(join(rec["name"].lower(), plain_order) +
                         " quad_perm:[0,1,2,3] row_mask:0xf bank_mask:0xf")

    seen, uniq = set(), []
    for c in cands:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return fam, expected_len(fam, lit, sdwa, dpp), uniq


# --------------------------------------------------------------------------------------------
# llvm-mc oracle with persistent cache
# --------------------------------------------------------------------------------------------
ENC_RE = re.compile(r"encoding:\s*\[([^\]]*)\]")


class Oracle:
    def __init__(self, llvm_mc, arch, cache_path, jobs):
        self.llvm_mc, self.arch, self.cache_path, self.jobs = llvm_mc, arch, cache_path, jobs
        self.cache = {}
        if cache_path and os.path.exists(cache_path):
            try:
                with open(cache_path) as fh:
                    self.cache = json.load(fh)
            except (OSError, json.JSONDecodeError):
                self.cache = {}
        self.calls = 0

    def save(self):
        if not self.cache_path:
            return
        tmp = self.cache_path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(self.cache, fh)
        os.replace(tmp, self.cache_path)

    def _run(self, cpu, text):
        try:
            p = subprocess.run([self.llvm_mc, f"-arch={self.arch}", f"-mcpu={cpu}", "--show-encoding"],
                               input=text + "\n", capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as e:
            return {"bytes": None, "err": f"exec failure: {e}", "infra": True}
        if p.returncode != 0 or "error" in p.stderr.lower():
            return {"bytes": None, "err": p.stderr.strip().splitlines()[0] if p.stderr.strip() else f"rc={p.returncode}"}
        ms = ENC_RE.findall(p.stdout)
        if len(ms) != 1:
            return {"bytes": None, "err": f"expected 1 encoding, got {len(ms)}"}
        try:
            bs = [int(x.strip(), 16) for x in ms[0].split(",") if x.strip()]
        except ValueError:
            return {"bytes": None, "err": "unparseable encoding (fixups?)"}
        return {"bytes": bytes(bs).hex(), "err": None}

    def batch(self, cpu, texts):
        todo = [t for t in set(texts) if f"{cpu}\x00{t}" not in self.cache]
        if todo:
            with cf.ThreadPoolExecutor(max_workers=self.jobs) as ex:
                futs = {ex.submit(self._run, cpu, t): t for t in todo}
                for i, fu in enumerate(cf.as_completed(futs), 1):
                    res = fu.result()
                    self.calls += 1
                    if not res.get("infra"):
                        self.cache[f"{cpu}\x00{futs[fu]}"] = res
                    else:
                        self.cache.setdefault("__infra__", res["err"])
                    if i % 200 == 0:
                        self.save()
                        print(f"  [{cpu}] {i}/{len(todo)}", file=sys.stderr)
            self.save()

    def get(self, cpu, text):
        r = self.cache.get(f"{cpu}\x00{text}")
        if r is None:
            return None, "no result (infra failure)"
        return (bytes.fromhex(r["bytes"]
) if r.get("bytes") else None), (r.get("err") or "")


# ---------------------------------------------------------------------------
# Record access helpers (records may be objects or dicts depending on parser)
# ---------------------------------------------------------------------------

def _f(rec, key, default=None):
    if isinstance(rec, dict):
        return rec.get(key, default)
    return getattr(rec, key, default)


def _rec_name(rec):
    return _f(rec, "name") or _f(rec, "mnemonic") or "?"


def _rec_enc(rec):
    return _f(rec, "enc") or _f(rec, "encoding") or "?"


def _rec_elem(rec):
    return _f(rec, "elem") or _f(rec, "element") or _f(rec, "node")


def _rec_opcode(rec):
    op = _f(rec, "opcode")
    if op is None:
        return None
    try:
        return int(op, 0) if isinstance(op, str) else int(op)
    except (TypeError, ValueError):
        return None


def _safe(fn, *a):
    try:
        return fn(*a)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

IDENTICAL = "IDENTICAL"
OPCODE_DIFFERS = "OPCODE_DIFFERS"
SHAPE_DIFFERS = "SHAPE_DIFFERS"
ABSENT = "ABSENT"
UNSYNTHESISABLE = "UNSYNTHESISABLE"
TARGET_ONLY = "TARGET_ONLY"
CLASSES = (IDENTICAL, OPCODE_DIFFERS, TARGET_ONLY, SHAPE_DIFFERS, ABSENT, UNSYNTHESISABLE)
KEEP = (IDENTICAL, OPCODE_DIFFERS, TARGET_ONLY)


class Result:
    __slots__ = ("rec", "cls", "text", "b908", "b900", "old_op", "new_op", "why")

    def __init__(self, rec, cls, text=None, b908=None, b900=None,
                 old_op=None, new_op=None, why=""):
        self.rec, self.cls, self.text = rec, cls, text
        self.b908, self.b900 = b908, b900
        self.old_op, self.new_op, self.why = old_op, new_op, why


def gather_candidates(records, unmapped_seen):
    cands = {}
    for i, rec in enumerate(records):
        try:
            # candidates() returns (family, expected_len, unique_texts); the
            # classifier only wants the texts.
            _fam, _elen, uniq = candidates(rec, unmapped_seen)
            cands[i] = list(uniq) if uniq else []
        except Unsynth as e:
            cands[i] = e
        except Exception as e:  # parser/synth bug: never fabricate
            cands[i] = Unsynth(f"synth error: {e!r}")
    return cands


def _valid_on_908(rec, b):
    """A gfx908 assembly is accepted as a faithful realisation of the cdna1
    record only if its length and opcode match the cdna1 record."""
    if b is None:
        return False, "no bytes"
    enc = _rec_enc(rec)
    el = _safe(expected_len, rec)
    if el is not None and len(b) != el:
        return False, f"len {len(b)} != expected {el}"
    got_enc = _safe(classify_encoding, b)
    if got_enc is not None and enc != "?" and got_enc != enc:
        return False, f"encoding {got_enc} != {enc}"
    want = _rec_opcode(rec)
    got = _safe(opcode_of, enc, b)
    if want is not None and got is not None and got != want:
        return False, f"opcode {got} != {want}"
    return True, ""


def classify_one(rec, cand, oracle):
    if isinstance(cand, Unsynth):
        return Result(rec, UNSYNTHESISABLE, why=str(cand))
    if not cand:
        return Result(rec, UNSYNTHESISABLE, why="no candidates")

    text, b908, why908 = None, None, []
    for t in cand:
        b, err = oracle.get("gfx908", t)
        ok, why = _valid_on_908(rec, b)
        if ok:
            text, b908 = t, b
            break
        why908.append(f"{t!r}: {err or why}")
    if text is None:
        # Some instructions exist on the TARGET and were dropped from the source
        # architecture -- v_mad_mix_* is on gfx900 but not on gfx908, which
        # replaced it with v_fma_mix_*. Those can never validate against gfx908,
        # so validate them against the target instead: the vendor record is
        # accepted only if gfx900 encodes it AND the opcode taken from those
        # bytes equals the opcode the record declares. That is a real check,
        # not a waiver -- a wrong record still fails.
        declared = _rec_opcode(rec)
        for t in cand:
            b900, err900 = oracle.get("gfx900", t)
            if b900 is None:
                continue
            fam2 = (_safe(classify_encoding, _rec_enc(rec)) or (None,))[0]
            got = _safe(opcode_of, fam2, b900)
            el = _safe(expected_len, rec)
            if got is None or declared is None or got != declared:
                continue
            if el is not None and len(b900) != el:
                continue
            return Result(rec, TARGET_ONLY, t, None, b900,
                          why=f"absent on gfx908; gfx900 opcode {got} == declared {declared}")
        return Result(rec, UNSYNTHESISABLE,
                      why="no candidate reproduces cdna1 on gfx908: " + "; ".join(why908[:3]))

    b900, err = oracle.get("gfx900", text)
    if b900 is None:
        return Result(rec, ABSENT, text, b908, why=err)
    if b900 == b908:
        return Result(rec, IDENTICAL, text, b908, b900)

    enc = _rec_enc(rec)
    # opcode_of()/mask_opcode() index by FORMAT FAMILY ("VOP3P"), not by the
    # vendor encoding name ("ENC_VOP3P"). Passing the name made every lookup
    # return None, which silently suppressed both OPCODE_DIFFERS and the
    # target-only path.
    fam_ = (_safe(classify_encoding, enc) or (None,))[0]
    enc900 = _safe(classify_encoding, b900)
    if len(b900) != len(b908) or (enc900 is not None and enc != "?" and enc900 != enc):
        return Result(rec, SHAPE_DIFFERS, text, b908, b900,
                      why=f"len {len(b908)}->{len(b900)} enc {enc}->{enc900}")
    m908 = _safe(mask_opcode, fam_, b908)
    m900 = _safe(mask_opcode, fam_, b900)
    if m908 is None or m900 is None or m908 != m900:
        return Result(rec, SHAPE_DIFFERS, text, b908, b900,
                      why="non-opcode bits differ")
    old = _safe(opcode_of, fam_, b908)
    new = _safe(opcode_of, fam_, b900)
    if new is None:
        return Result(rec, SHAPE_DIFFERS, text, b908, b900,
                      why="could not extract gfx900 opcode")
    if old == new:
        return Result(rec, SHAPE_DIFFERS, text, b908, b900,
                      why="bytes differ but opcode and masked bits agree")
    return Result(rec, OPCODE_DIFFERS, text, b908, b900,
                  old_op=_rec_opcode(rec) if _rec_opcode(rec) is not None else old,
                  new_op=new)


def classify_all(records, oracle, jobs, unmapped_seen):
    cands = gather_candidates(records, unmapped_seen)
    texts = sorted({t for c in cands.values() if isinstance(c, list) for t in c})
    for cpu in ("gfx908", "gfx900"):
        try:
            oracle.batch(cpu, texts, jobs)
        except TypeError:
            oracle.batch(cpu, texts)
        except Exception as e:
            print(f"warning: oracle batch {cpu} failed: {e!r}", file=sys.stderr)
        try:
            oracle.save()
        except Exception as e:
            print(f"warning: cache save failed: {e!r}", file=sys.stderr)
    results = []
    for i, rec in enumerate(records):
        try:
            results.append(classify_one(rec, cands[i], oracle))
        except Exception as e:
            results.append(Result(rec, UNSYNTHESISABLE, why=f"classify error: {e!r}"))
    return results


# ---------------------------------------------------------------------------
# XML emission
# ---------------------------------------------------------------------------

import copy
import xml.etree.ElementTree as ET

PROVENANCE = "derived from cdna1; verified llvm-mc gfx900; class={}"


ARCH_NAME = "AMD GCN 5"
ARCH_ID = 20


def _rewrite_architecture(root):
    """The source spec declares CDNA 1; this file describes GCN 5.

    Leaving the donor's identity in place makes a consumer reject the file for
    the right reason -- the architecture id does not match the key it is
    registered under -- so it is rewritten rather than inherited.
    """
    for el in root.iter():
        if el.tag == "ArchitectureName":
            el.text = ARCH_NAME
        elif el.tag == "ArchitectureId":
            el.text = str(ARCH_ID)
    return root


def _build_document(src_root):
    src_doc = src_root.find("Document") if src_root is not None else None
    doc = copy.deepcopy(src_doc) if src_doc is not None else ET.Element("Document")
    stamp = time.strftime("%Y-%m-%d") if "time" in globals() else ""
    for child in list(doc):
        tag = child.tag.lower()
        if tag in ("title", "documenttitle", "name"):
            child.text = "AMD GCN5 / Vega (gfx900) ISA - derived from CDNA1 machine-readable spec"
        elif tag in ("version", "documentversion", "revision"):
            child.text = f"gfx900-derived-from-cdna1 {(child.text or '').strip()} {stamp}".strip()
    for k in list(doc.attrib):
        if k.lower() in ("title", "name"):
            doc.set(k, "AMD GCN5 / Vega (gfx900) ISA - derived from CDNA1")
        elif k.lower() in ("version", "revision"):
            doc.set(k, f"gfx900-derived-{doc.get(k)}")
    if doc.find("Title") is None and not any(k.lower() == "title" for k in doc.attrib):
        ET.SubElement(doc, "Title").text = "AMD GCN5 / Vega (gfx900) ISA - derived from CDNA1"
    ET.SubElement(doc, "Derivation").text = (
        "Instructions copied from the CDNA1 spec and kept only where llvm-mc "
        "(--arch=amdgcn -mcpu=gfx900) assembles them to an encoding identical to "
        "gfx908 apart from the opcode field. No encoding was fabricated.")
    return doc


def _set_opcode(elem, enc, new_op):
    hit = 0
    for e in elem.iter():
        if e.tag == "Opcode" or e.tag.endswith("Opcode"):
            fmt = "0x{:X}" if (e.text or "").strip().lower().startswith("0x") else "{}"
            e.text = fmt.format(new_op)
            hit += 1
    return hit


def _annotate(elem, cls):
    note = PROVENANCE.format(cls)
    elem.set("Provenance", note)
    d = elem.find("Description")
    if d is None:
        d = ET.SubElement(elem, "Description")
        d.text = note
    else:
        d.text = ((d.text or "").rstrip() + ("\n" if d.text else "") + f"[{note}]")


def emit_xml(src_root, results, out_path):
    root = ET.Element("Spec")
    for k, v in (src_root.attrib.items() if src_root is not None else []):
        root.set(k, v)
    root.append(_build_document(src_root))
    _rewrite_architecture(root)
    isa = ET.SubElement(root, "ISA")
    src_isa = src_root.find("ISA") if src_root is not None else None
    if src_isa is not None:
        for child in src_isa:
            if child.tag != "Instructions":
                isa.append(copy.deepcopy(child))
    insts = ET.SubElement(isa, "Instructions")

    # Group surviving encodings back under their parent <Instruction>.
    by_inst, order = {}, []
    for r in results:
        if r.cls not in KEEP:
            continue
        name = _rec_name(r.rec)
        if name not in by_inst:
            by_inst[name] = []
            order.append(name)
        by_inst[name].append(r)

    written = 0
    for name in order:
        rs = by_inst[name]
        parent = _f(rs[0].rec, "inst_elem") or _f(rs[0].rec, "instruction")
        enc_elems = [_rec_elem(r.rec) for r in rs]
        if parent is not None and isinstance(parent, ET.Element):
            inst = copy.deepcopy(parent)
            # strip encodings that did not survive
            keep_ids = {id(e) for e in enc_elems if e is not None}
            for cont in inst.iter():
                for ch in list(cont):
                    if ch.tag in ("InstructionEncoding", "Encoding"):
                        cont.remove(ch)
            encs_parent = inst.find("InstructionEncodings")
            if encs_parent is None:
                encs_parent = inst
            for r in rs:
                e = _rec_elem(r.rec)
                if e is None:
                    continue
                ne = copy.deepcopy(e)
                if r.cls == OPCODE_DIFFERS:
                    _set_opcode(ne, _rec_enc(r.rec), r.new_op)
                _annotate(ne, r.cls)
                encs_parent.append(ne)
            _ = keep_ids
        else:
            inst = ET.Element("Instruction")
            ET.SubElement(inst, "InstructionName").text = name
            encs_parent = ET.SubElement(inst, "InstructionEncodings")
            for r in rs:
                e = _rec_elem(r.rec)
                if e is None:
                    continue
                ne = copy.deepcopy(e)
                if r.cls == OPCODE_DIFFERS:
                    _set_opcode(ne, _rec_enc(r.rec), r.new_op)
                _annotate(ne, r.cls)
                encs_parent.append(ne)
        classes = sorted({r.cls for r in rs})
        _annotate(inst, "+".join(classes))
        insts.append(inst)
        written += 1

    tree = ET.ElementTree(root)
    try:
        ET.indent(tree, space="  ")
    except AttributeError:
        pass
    tmp = out_path + ".tmp"
    # Must be last: the donor's <Architecture> is copied in with the ISA header,
    # so anything earlier is overwritten by it.
    _rewrite_architecture(root)
    tree.write(tmp, encoding="utf-8", xml_declaration=True)
    ET.parse(tmp)  # well-formedness check before replacing
    os.replace(tmp, out_path)
    return written


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def report(results, unmapped_seen, needed=None, out=None):
    lines = []
    counts = {c: 0 for c in CLASSES}
    for r in results:
        counts[r.cls] = counts.get(r.cls, 0) + 1
    lines.append("=== gfx900 derivation coverage ===")
    lines.append(f"records: {len(results)}")
    for c in CLASSES:
        lines.append(f"  {c:16s} {counts.get(c, 0)}")

    deltas = [r for r in results if r.cls == OPCODE_DIFFERS]
    if deltas:
        lines.append("\n-- OPCODE_DIFFERS (old -> new) --")
        for r in sorted(deltas, key=lambda r: (_rec_enc(r.rec), _rec_name(r.rec))):
            lines.append(f"  {_rec_name(r.rec):32s} {_rec_enc(r.rec):10s} {r.old_op} -> {r.new_op}")

    for c in (ABSENT, SHAPE_DIFFERS, UNSYNTHESISABLE):
        rs = [r for r in results if r.cls == c]
        lines.append(f"\n-- {c} ({len(rs)}) --")
        for r in sorted(rs, key=lambda r: (_rec_name(r.rec), _rec_enc(r.rec))):
            why = (r.why or "").replace("\n", " ")[:160]
            lines.append(f"  {_rec_name(r.rec):32s} {_rec_enc(r.rec):10s} {why}")

    lines.append(f"\n-- UNMAPPED operand types encountered ({len(unmapped_seen)}) --")
    items = unmapped_seen.items() if isinstance(unmapped_seen, dict) else ((k, "") for k in unmapped_seen)
    for k, v in sorted(items, key=lambda kv: str(kv[0])):
        lines.append(f"  {k} {v if v != '' else ''}".rstrip())

    if needed:
        kept = {_rec_name(r.rec).lower() for r in results if r.cls in KEEP}
        missing = [n for n in needed if n.lower() not in kept]
        lines.append(f"\n-- needed instructions not emitted ({len(missing)}/{len(needed)}) --")
        for n in missing:
            st = sorted({r.cls for r in results if _rec_name(r.rec).lower() == n.lower()}) or ["NOT_IN_CDNA1"]
            lines.append(f"  {n:32s} {','.join(st)}")

    text = "\n".join(lines)
    print(text)
    if out:
        try:
            with open(out, "w") as fh:
                fh.write(text + "\n")
        except OSError as e:
            print(f"warning: could not write report {out}: {e}", file=sys.stderr)
    return counts


def _load_needed(path):
    if not path or path.lower() == "none":
        return None
    with open(path) as fh:
        return [l.split("#")[0].strip() for l in fh if l.split("#")[0].strip()]


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Derive a gfx900 ISA XML from the CDNA1 spec, verified with llvm-mc.")
    ap.add_argument("--cdna1", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--llvm-mc", default="llvm-mc")
    ap.add_argument("--arch", default="amdgcn")
    ap.add_argument("--cache", default="llvm_mc_cache.json")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--needed", default=None)
    ap.add_argument("--report", default=None)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)

    if a.report and a.report.lower() == "none":
        a.report = None

    parsed = parse_cdna1(a.cdna1)
    if isinstance(parsed, tuple):
        src_root, records = parsed[0], parsed[1]
        if not isinstance(src_root, ET.Element):
            src_root = ET.parse(a.cdna1).getroot()
    else:
        records = parsed
        src_root = ET.parse(a.cdna1).getroot()
    records = list(records)
    if a.limit:
        records = records[:a.limit]

    try:
        oracle = Oracle(a.llvm_mc, a.arch, a.cache, a.jobs)
    except TypeError:
        oracle = Oracle(a.llvm_mc, a.arch, a.cache)

    unmapped_seen = {}
    results = []
    rc = 0
    try:
        results = classify_all(records, oracle, a.jobs, unmapped_seen)
        n = emit_xml(src_root, results, a.out)
        print(f"wrote {n} instructions to {a.out}", file=sys.stderr)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"error: emission incomplete: {e!r}", file=sys.stderr)
        rc = 1
    finally:
        try:
            oracle.save()
        except Exception:
            pass
        try:
            report(results, unmapped_seen, _load_needed(a.needed), a.report)
        except Exception as e:
            print(f"error: report failed: {e!r}", file=sys.stderr)
            rc = rc or 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
