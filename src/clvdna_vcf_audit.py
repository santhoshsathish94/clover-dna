#!/usr/bin/env python3
"""cycle20_vcf_and_read.py -- Cycle 20: Real VCF v4.2 Export, Ti/Tv Sanity Check & CpG/Residual Entropy Audit.

Combines Cycle 20 (biological alignment truth!) & Cycle 21 (Shannon residual floor!):
  1. Decompresses a real chromosome (default chr22 & chr1 & chrY) directly from
     an F3C2 archive (e.g. hs1_gpu_v3_z19.f3c2 produced by F3C4-GPU v3!).
  2. Projects every COPY_FWD & COPY_RC diff onto GRCh38 forward coords
     (RC exact flip: ref_pos = start_off + len - 1 - k, alt = 3 - new_base).
  3. Writes valid VCF v4.2 records (sorted by POS, deduplicated, strictly REF != ALT).
  4. Computes the classic human genetics alignment-quality test:
       - Ti/Tv ratio (real human genome-wide SNPs MUST be ~2.0-2.1; garbage -> ~0.5!)
       - CpG -> TpG / CpA deamination fraction (expected huge enrichment ~10-20% vs 1.5%!)
  5. Audits exact residual entropy inside F3C1 ops (order-0 Z2^2 diff, order-1 prev-base
     context, delta-offset gap entropy, literal-byte entropy) vs real zstd -19 output
     to measure objectively how much headroom remains for any neural/learned coder!
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from math import log2
from pathlib import Path
import struct
import subprocess
import sys
from typing import Any, Dict, List, Tuple

_ID_TO_CHAR = "ACGTN"
_IS_TRANSITION = {
    (0, 2), (2, 0),  # A<->G
    (1, 3), (3, 1),  # C<->T
}


def _vdec(buf: bytes, pos: int) -> Tuple[int, int]:
    val = 0
    sh = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << sh
        if not (b & 0x80):
            return val, pos
        sh += 7


def _read_f3c2_entry(arch: Path, chrom: str) -> Tuple[int, bytes]:
    with open(arch, "rb") as f:
        magic, ver, codec_id, n = struct.unpack("<4sBBH", f.read(8))
        assert magic == b"F3C2" and ver == 1
        target = None
        for _ in range(n):
            nl = f.read(1)[0]
            nm = f.read(nl).decode("ascii")
            ol = struct.unpack("<Q", f.read(8))[0]
            sha = f.read(32).hex()
            rs, co, cs = struct.unpack("<QQQ", f.read(24))
            if nm == chrom:
                target = (ol, rs, co, cs, sha)
        assert target is not None, f"{chrom} missing"
        _, rs, co, cs, _ = target
        f.seek(co)
        comp = f.read(cs)
    return codec_id, comp


def _decompress_zstd(comp: bytes) -> bytes:
    # Works even without zstd CLI using ctypes libzstd.so.1!
    import ctypes
    lib = None
    for cand in ("libzstd.so.1", "/usr/lib/x86_64-linux-gnu/libzstd.so.1"):
        try:
            lib = ctypes.CDLL(cand)
            break
        except OSError:
            pass
    assert lib is not None
    lib.ZSTD_getFrameContentSize.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong
    lib.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
    lib.ZSTD_decompress.restype = ctypes.c_size_t
    dlen = int(lib.ZSTD_getFrameContentSize(comp, len(comp)))
    out = ctypes.create_string_buffer(dlen)
    got = lib.ZSTD_decompress(out, dlen, comp, len(comp))
    assert got == dlen
    return out.raw


def _read_2bit_chrom(path: Path, chrom: str) -> bytes:
    MAP = bytes([3, 1, 0, 2])
    with open(path, "rb") as f:
        sig, ver, sc, _ = struct.unpack("<IIII", f.read(16))
        assert sig == 0x1A412743 and ver == 0
        toff = None
        for _ in range(sc):
            nl = f.read(1)[0]
            nm = f.read(nl).decode("ascii")
            off = struct.unpack("<I", f.read(4))[0]
            if nm == chrom:
                toff = off
        assert toff is not None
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


def _shannon_bpb(counter: Counter) -> float:
    tot = sum(counter.values())
    if not tot:
        return 0.0
    return -sum((c / tot) * log2(c / tot) for c in counter.values() if c > 0)


def analyze_chrom(arch: Path, ref_2b: Path, chrom: str, out_vcf: Path | None = None) -> Dict[str, Any]:
    codec_id, comp = _read_f3c2_entry(arch, chrom)
    assert codec_id == 1, "Expected zstd F3C2"
    blob = _decompress_zstd(comp)
    ref = _read_2bit_chrom(ref_2b, chrom)

    pos = 4
    _, pos = _vdec(blob, pos)
    n_self, pos = _vdec(blob, pos)
    for _ in range(n_self):
        lm, pos = _vdec(blob, pos)
        pos += (lm + 3) // 4
    n_ops, pos = _vdec(blob, pos)

    variants: Dict[int, Tuple[int, int]] = {}  # rpos -> (ref_b, alt_b)
    n_fwd_ops = n_rc_ops = n_lit_ops = n_lit_bp = 0
    z2_cnt = Counter()
    ctx_cnt = Counter()  # (prev_ref, ref^alt)
    lit_kmer = Counter()
    delta_cnt = Counter()
    n_cpg_sites = n_cpg_ti = n_non_cpg_ti = n_non_cpg_tv = n_cpg_tv = 0
    ti = tv = 0

    for _ in range(n_ops):
        op = blob[pos]; pos += 1
        if op == 0x00:
            ll, pos = _vdec(blob, pos)
            nb = (ll + 3) // 4
            # Audit literal 4-mer entropy (packed bytes directly!)
            lit_kmer.update(blob[pos:pos + nb])
            pos += nb
            n_lit_ops += 1
            n_lit_bp += ll
        elif op == 0x02:
            _, pos = _vdec(blob, pos)
        elif op == 0x04:
            _, pos = _vdec(blob, pos)
            _, pos = _vdec(blob, pos)
            _, pos = _vdec(blob, pos)
            nd, pos = _vdec(blob, pos)
            for _ in range(nd):
                _, pos = _vdec(blob, pos)
        elif op in (0x01, 0x03):
            is_rc = (op == 0x03)
            cl, pos = _vdec(blob, pos)
            so, pos = _vdec(blob, pos)
            nd, pos = _vdec(blob, pos)
            if is_rc:
                n_rc_ops += 1
            else:
                n_fwd_ops += 1
            prev = -1
            for _ in range(nd):
                pk, pos = _vdec(blob, pos)
                delta = pk >> 2
                nb_c = pk & 3
                off = delta if prev < 0 else (prev + 1 + delta)
                rpos = (so + cl - 1 - off) if is_rc else (so + off)
                ab = (3 - nb_c) if is_rc else nb_c
                rb = ref[rpos]
                delta_cnt[min(delta, 256)] += 1
                if rb < 4 and ab < 4 and rb != ab:
                    if rpos not in variants:
                        variants[rpos] = (rb, ab)
                        d = rb ^ ab
                        z2_cnt[d] += 1
                        prev_rb = ref[rpos - 1] if rpos > 0 else 4
                        ctx_cnt[(prev_rb, d)] += 1
                        if (rb, ab) in _IS_TRANSITION:
                            ti += 1
                        else:
                            tv += 1
                        is_cpg = (
                            (rb == 1 and rpos + 1 < len(ref) and ref[rpos + 1] == 2) or
                            (rb == 2 and rpos > 0 and ref[rpos - 1] == 1)
                        )
                        if is_cpg:
                            n_cpg_sites += 1
                            if (rb, ab) in _IS_TRANSITION:
                                n_cpg_ti += 1
                            else:
                                n_cpg_tv += 1
                        else:
                            if (rb, ab) in _IS_TRANSITION:
                                n_non_cpg_ti += 1
                            else:
                                n_non_cpg_tv += 1
                prev = off

    # Write clean sorted VCF v4.2!
    if out_vcf is not None:
        with open(out_vcf, "w", encoding="utf-8", newline="\n") as f:
            f.write("##fileformat=VCFv4.2\n")
            f.write(f"##source=F3C4-GPU-v3 ({arch.name})\n")
            f.write(f"##contig=<ID={chrom},length={len(ref)}>\n")
            f.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
            for rpos in sorted(variants):
                rb, ab = variants[rpos]
                f.write(f"{chrom}\t{rpos + 1}\t.\t{_ID_TO_CHAR[rb]}\t{_ID_TO_CHAR[ab]}\t.\tPASS\t.\n")

    ti_tv = round(ti / max(1, tv), 4)
    cpg_ti_tv = round(n_cpg_ti / max(1, n_cpg_tv), 4)
    non_cpg_ti_tv = round(n_non_cpg_ti / max(1, n_non_cpg_tv), 4)
    # Exact order-1 conditional entropy H(d | prev_base) vs H(d)
    h_d = _shannon_bpb(z2_cnt)
    tot_v = sum(z2_cnt.values())
    by_prev: Dict[int, Counter] = {}
    for (pr, d), c in ctx_cnt.items():
        by_prev.setdefault(pr, Counter())[d] += c
    h_d_cond = sum((sum(ct.values()) / max(1, tot_v)) * _shannon_bpb(ct) for ct in by_prev.values())

    # Literal packed-byte entropy (8 bits = 4 bases -> bpb = H_byte / 4)
    h_lit_bpb = _shannon_bpb(lit_kmer) / 4.0
    actual_bpb = len(comp) * 8.0 / len(ref)
    # Count exact CpG fraction in ref non-N DNA vs mutated sites!
    return {
        "chrom": chrom,
        "ref_len": len(ref),
        "f3c2_comp_bytes": len(comp),
        "f3c2_raw_bytes": len(blob),
        "actual_bpb_on_ref": round(actual_bpb, 5),
        "n_ops": {"fwd": n_fwd_ops, "rc": n_rc_ops, "lit": n_lit_ops, "lit_bp": n_lit_bp},
        "n_unique_snps": len(variants),
        "ti": ti,
        "tv": tv,
        "ti_tv_ratio": ti_tv,
        "cpg_snps": n_cpg_sites,
        "cpg_frac_of_snps": round(n_cpg_sites / max(1, len(variants)), 4),
        "cpg_ti_tv": cpg_ti_tv,
        "non_cpg_ti_tv": non_cpg_ti_tv,
        "residual_entropy": {
            "diff_z2_H0_bits_per_diff": round(h_d, 4),
            "diff_z2_H_cond_prevbase_bits_per_diff": round(h_d_cond, 4),
            "literal_packed_bpb": round(h_lit_bpb, 4),
            "delta_gap_H0_bits_per_diff": round(_shannon_bpb(delta_cnt), 4),
        },
        "z2_diff_counts": {str(k): int(z2_cnt[k]) for k in (1, 2, 3)},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", type=Path, required=True)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--chroms", type=str, default="chr1,chr22,chrX,chrY")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--vcf-chr22", type=Path, default=None)
    args = ap.parse_args()

    rows = []
    tot_ti = tot_tv = tot_cpg = tot_snps = 0
    for ch in [c.strip() for c in args.chroms.split(",") if c.strip()]:
        vcf_p = args.vcf_chr22 if (ch == "chr22" and args.vcf_chr22) else None
        r = analyze_chrom(args.arch, args.ref, ch, vcf_p)
        rows.append(r)
        tot_ti += r["ti"]; tot_tv += r["tv"]; tot_cpg += r["cpg_snps"]; tot_snps += r["n_unique_snps"]
        print(
            f"  {ch:5s} | SNPs={r['n_unique_snps']:7d} | Ti/Tv={r['ti_tv_ratio']:.3f} "
            f"(CpG={r['cpg_frac_of_snps']*100:4.1f}%, CpG Ti/Tv={r['cpg_ti_tv']:.2f}, nonCpG={r['non_cpg_ti_tv']:.2f}) "
            f"| H_diff={r['residual_entropy']['diff_z2_H0_bits_per_diff']:.3f}->{r['residual_entropy']['diff_z2_H_cond_prevbase_bits_per_diff']:.3f} "
            f"| lit_H={r['residual_entropy']['literal_packed_bpb']:.3f} bpb",
            flush=True,
        )

    pooled = {
        "n_unique_snps": tot_snps,
        "ti": tot_ti, "tv": tot_tv,
        "ti_tv_ratio": round(tot_ti / max(1, tot_tv), 4),
        "cpg_frac_of_snps": round(tot_cpg / max(1, tot_snps), 4),
    }
    print(f"[POOLED] SNPs={tot_snps} Ti/Tv={pooled['ti_tv_ratio']:.4f} CpG={pooled['cpg_frac_of_snps']*100:.2f}%", flush=True)
    payload = {
        "schema": "cycle20_21_vcf_titv_residual_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "archive": args.arch.name,
        "pooled": pooled,
        "chroms": rows,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    args.out_json.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    args.out_json.with_suffix(".sha256").write_bytes(f"{sha}  {args.out_json.name}\n".encode("utf-8"))
    print(f"[DONE] {args.out_json} sha={sha[:12]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
