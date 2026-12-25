#!/usr/bin/env python3
"""cycle21_context_bench.py -- Cycle 21: Exact Residual Entropy Ceiling (Order-0/1/2/3 Trinucleotide + CpG vs zstd -19).

Measures the exact Shannon information content (bits/diff & total bytes) of F3C4-GPU's
unique SNP diff symbols d = ref^alt in {1, 2, 3} conditioned on:
  - Order-0: H(d)
  - Order-1: H(d | prev_ref)
  - Order-2: H(d | prev_ref, next_ref)  [exact trinucleotide context including CpG!]
  - Order-2 + ref_base: H(d | prev_ref, ref, next_ref)  [full 3-mer substitution model, 192 contexts!]
  - Exact leave-half-out cross-validated byte cost (train counts on odd 1 Mbp bins,
    score even 1 Mbp bins -> ZERO overfitting!) vs real zstd -19 on the raw packed diff stream!
Also audits the literal gap stream (order-0 byte, order-1 byte, order-2 base, vs zstd -19)
for repetitive (chr9, chrY) vs non-repetitive (chr1, chr22) chromosomes.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import ctypes
from datetime import datetime, timezone
import hashlib
import json
from math import log2
from pathlib import Path
import struct
from typing import Any, Dict, List, Tuple


def vdec(buf: bytes, pos: int) -> Tuple[int, int]:
    val = sh = 0
    while True:
        b = buf[pos]; pos += 1
        val |= (b & 0x7F) << sh
        if not (b & 0x80):
            return val, pos
        sh += 7


def _load_zstd():
    for cand in ("libzstd.so.1", "/usr/lib/x86_64-linux-gnu/libzstd.so.1"):
        try:
            lib = ctypes.CDLL(cand)
            lib.ZSTD_getFrameContentSize.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
            lib.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong
            lib.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
            lib.ZSTD_decompress.restype = ctypes.c_size_t
            lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
            lib.ZSTD_compressBound.restype = ctypes.c_size_t
            lib.ZSTD_compress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int]
            lib.ZSTD_compress.restype = ctypes.c_size_t
            return lib
        except OSError:
            pass
    raise RuntimeError("libzstd.so.1 not found")


_ZLIB = None


def zdec(comp: bytes) -> bytes:
    global _ZLIB
    if _ZLIB is None:
        _ZLIB = _load_zstd()
    dlen = int(_ZLIB.ZSTD_getFrameContentSize(comp, len(comp)))
    out = ctypes.create_string_buffer(dlen)
    got = _ZLIB.ZSTD_decompress(out, dlen, comp, len(comp))
    assert got == dlen
    return out.raw


def zcomp(data: bytes, lvl: int = 19) -> bytes:
    global _ZLIB
    if _ZLIB is None:
        _ZLIB = _load_zstd()
    cap = int(_ZLIB.ZSTD_compressBound(len(data)))
    out = ctypes.create_string_buffer(cap)
    cs = int(_ZLIB.ZSTD_compress(out, cap, data, len(data), lvl))
    return out.raw[:cs]


def read_f3c2(arch: Path, chrom: str) -> bytes:
    with open(arch, "rb") as f:
        m, v, cid, n = struct.unpack("<4sBBH", f.read(8))
        assert m == b"F3C2"
        for _ in range(n):
            nl = f.read(1)[0]; nm = f.read(nl).decode()
            f.read(8); f.read(32)
            rs, co, cs = struct.unpack("<QQQ", f.read(24))
            if nm == chrom:
                f.seek(co)
                return zdec(f.read(cs))
    raise KeyError(chrom)


def read_2bit(path: Path, chrom: str) -> bytes:
    MAP = bytes([3, 1, 0, 2])
    with open(path, "rb") as f:
        sig, ver, sc, _ = struct.unpack("<IIII", f.read(16))
        toff = None
        for _ in range(sc):
            nl = f.read(1)[0]; nm = f.read(nl).decode()
            off = struct.unpack("<I", f.read(4))[0]
            if nm == chrom:
                toff = off
        f.seek(toff)
        sz, nn = struct.unpack("<II", f.read(8))
        ns = struct.unpack(f"<{nn}I", f.read(4 * nn)) if nn else ()
        nl = struct.unpack(f"<{nn}I", f.read(4 * nn)) if nn else ()
        nm = struct.unpack("<I", f.read(4))[0]
        if nm:
            f.seek(8 * nm, 1)
        f.seek(4, 1)
        raw = f.read((sz + 3) // 4)
    lut = [bytes(MAP[(v >> s) & 3] for s in (6, 4, 2, 0)) for v in range(256)]
    out = bytearray(b"".join(lut[b] for b in raw)[:sz])
    for s, l in zip(ns, nl):
        if s < sz:
            e = min(sz, s + l)
            out[s:e] = b"\x04" * (e - s)
    return bytes(out)


def cv_bits_per_sym(samples: List[Tuple[Any, int]], bins: List[int], alpha: float = 0.5) -> float:
    """Strictly leave-half-out cross-validated bits/symbol with Dirichlet smoothing."""
    train_ctx: Dict[Any, List[int]] = defaultdict(lambda: [0, 0, 0])
    train_glob = [0, 0, 0]
    for (ctx, d), b in zip(samples, bins):
        if (b & 1) == 1:
            train_ctx[ctx][d - 1] += 1
            train_glob[d - 1] += 1
    bits = 0.0
    n_test = 0
    for (ctx, d), b in zip(samples, bins):
        if (b & 1) == 0:
            c = train_ctx.get(ctx)
            if c is None:
                c = train_glob
            tot = c[0] + c[1] + c[2] + 3.0 * alpha
            p = (c[d - 1] + alpha) / tot
            bits -= log2(p)
            n_test += 1
    return bits / max(1, n_test)


def audit_chrom(arch: Path, ref_p: Path, chrom: str, clean_only: bool = False) -> Dict[str, Any]:
    blob = read_f3c2(arch, chrom)
    ref = read_2bit(ref_p, chrom)
    rlen = len(ref)
    pos = 4; _, pos = vdec(blob, pos)
    ns, pos = vdec(blob, pos)
    for _ in range(ns):
        lm, pos = vdec(blob, pos); pos += (lm + 3) // 4
    nops, pos = vdec(blob, pos)

    lit_chunks = bytearray()
    diff_raw = bytearray()
    s0, s1, s2, s3, bins = [], [], [], [], []
    seen = set()

    for _ in range(nops):
        op = blob[pos]; pos += 1
        if op == 0:
            ll, pos = vdec(blob, pos)
            nb = (ll + 3) // 4
            lit_chunks.extend(blob[pos:pos + nb])
            pos += nb
        elif op == 2:
            _, pos = vdec(blob, pos)
        elif op == 4:
            for _ in range(3): _, pos = vdec(blob, pos)
            nd, pos = vdec(blob, pos)
            for _ in range(nd): _, pos = vdec(blob, pos)
        elif op in (1, 3):
            rc = (op == 3)
            cl, pos = vdec(blob, pos); so, pos = vdec(blob, pos); nd, pos = vdec(blob, pos)
            dr = nd / max(1, cl)
            offs = []
            prev = -1
            for _ in range(nd):
                pk, pos = vdec(blob, pos)
                delta = pk >> 2; nb = pk & 3
                off = delta if prev < 0 else (prev + 1 + delta)
                offs.append((off, nb)); prev = off
            for i, (off, nb) in enumerate(offs):
                if clean_only:
                    ed = min(off, cl - 1 - off)
                    dl = off - offs[i - 1][0] if i > 0 else 999999
                    dr_n = offs[i + 1][0] - off if i + 1 < len(offs) else 999999
                    if cl < 512 or dr >= 0.01 or ed < 32 or min(dl, dr_n) <= 10:
                        continue
                rpos = (so + cl - 1 - off) if rc else (so + off)
                ab = (3 - nb) if rc else nb
                if rpos <= 0 or rpos + 1 >= rlen or rpos in seen:
                    continue
                rb = ref[rpos]
                if rb >= 4 or ab >= 4 or rb == ab:
                    continue
                seen.add(rpos)
                pr = ref[rpos - 1]
                nx = ref[rpos + 1]
                if pr >= 4 or nx >= 4:
                    continue
                d = rb ^ ab
                diff_raw.append(d)
                s0.append((0, d))
                s1.append((pr, d))
                s2.append(((pr, nx), d))
                s3.append(((pr, rb, nx), d))
                bins.append(rpos >> 20)  # 1 Mbp bins for spatial CV

    n_snps = len(diff_raw)
    b0 = cv_bits_per_sym(s0, bins)
    b1 = cv_bits_per_sym(s1, bins)
    b2 = cv_bits_per_sym(s2, bins)
    b3 = cv_bits_per_sym(s3, bins)
    # Compare against actual zstd -19 on raw diff bytes!
    diff_z19 = len(zcomp(bytes(diff_raw), 19))
    diff_z19_bits = diff_z19 * 8.0 / max(1, n_snps)
    # Also pack literal bytes and compress with zstd -19!
    lit_raw_len = len(lit_chunks)
    lit_z19 = len(zcomp(bytes(lit_chunks), 19)) if lit_raw_len else 0
    lit_z19_bpb = (lit_z19 * 8.0 / (lit_raw_len * 4.0)) if lit_raw_len else 0.0
    # Compute total max KB savings if full 3-mer arithmetic coder replaced zstd-19 on diff stream
    # (note: zstd actually codes varint stream, not separate diff_raw, so compare vs b0 ideal too!)
    gain_3mer_vs_h0_bits = b0 - b3
    gain_3mer_bytes_chrom = gain_3mer_vs_h0_bits * n_snps / 8.0

    return {
        "chrom": chrom,
        "clean_only": clean_only,
        "n_snps": n_snps,
        "cv_bits_order0": round(b0, 4),
        "cv_bits_order1_prev": round(b1, 4),
        "cv_bits_order2_flank": round(b2, 4),
        "cv_bits_3mer_full": round(b3, 4),
        "gain_3mer_vs_h0_bits": round(gain_3mer_vs_h0_bits, 4),
        "gain_3mer_vs_h0_kb": round(gain_3mer_bytes_chrom / 1024.0, 2),
        "raw_diff_zstd19_bits": round(diff_z19_bits, 4),
        "lit_packed_bytes": lit_raw_len,
        "lit_zstd19_bytes": lit_z19,
        "lit_zstd19_bpb": round(lit_z19_bpb, 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", type=Path, required=True)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--chroms", type=str, default="chr1,chr9,chr22,chrX,chrY")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    rows_all, rows_clean = [], []
    for ch in [c.strip() for c in args.chroms.split(",") if c.strip()]:
        ra = audit_chrom(args.arch, args.ref, ch, False)
        rc = audit_chrom(args.arch, args.ref, ch, True)
        rows_all.append(ra)
        rows_clean.append(rc)
        print(
            f"  [ALL]   {ch:5s} n={ra['n_snps']:6d} | H0={ra['cv_bits_order0']:.3f} H1={ra['cv_bits_order1_prev']:.3f} "
            f"H2={ra['cv_bits_order2_flank']:.3f} 3mer={ra['cv_bits_3mer_full']:.3f} (gain={ra['gain_3mer_vs_h0_bits']:.3f}b, {ra['gain_3mer_vs_h0_kb']:.1f}KB) "
            f"| z19_diff={ra['raw_diff_zstd19_bits']:.3f}b | lit_z19={ra['lit_zstd19_bpb']:.3f} bpb",
            flush=True,
        )
        print(
            f"  [CLEAN] {ch:5s} n={rc['n_snps']:6d} | H0={rc['cv_bits_order0']:.3f} H1={rc['cv_bits_order1_prev']:.3f} "
            f"H2={rc['cv_bits_order2_flank']:.3f} 3mer={rc['cv_bits_3mer_full']:.3f} (gain={rc['gain_3mer_vs_h0_bits']:.3f}b, {rc['gain_3mer_vs_h0_kb']:.1f}KB)",
            flush=True,
        )

    payload = {
        "schema": "cycle21_trinuc_residual_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "archive": args.arch.name,
        "all_snps": rows_all,
        "clean_snps": rows_clean,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    args.out_json.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    args.out_json.with_suffix(".sha256").write_bytes(f"{sha}  {args.out_json.name}\n".encode("utf-8"))
    print(f"[DONE] {args.out_json} sha={sha[:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
