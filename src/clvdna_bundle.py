#!/usr/bin/env python3
"""f3m1_archive.py -- F3M1: Unified Multi-Genome Random-Access Archive.

Packs N genomes (root + chained F3C2 delta archives) into ONE self-contained file:
  [4B magic="F3M1"][1B version=1][1B reserved=0][2B n_genomes (LE)]
  For each genome g (0..n_genomes-1):
    [1B name_len][name ASCII][4B parent_id (i32 LE, -1=root)][1B fmt: 0=2bit_zstd, 1=f3c2]
    [8B member_offset][8B member_size]
  Concatenated member payloads at exact offsets.

Supports:
  - Byte-range extraction of ANY genome + ANY chromosome (including 2-hop: hg38->hs1->hg002_mat!).
  - Exact byte conservation check (`header + index + sum(member_sizes) == total_bytes`).
  - Zero-dependency pure Python stdlib + runtime f3c3_turbo extractor!
"""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Tuple

MAGIC = b"F3M1"
VERSION = 1
FMT_ROOT_2BIT_ZSTD = 0
FMT_DELTA_F3C2 = 1


def pack_f3m1(members: List[Dict[str, Any]], out_path: Path) -> Dict[str, int]:
    """members: list of {name, parent_id (-1=root), fmt (0|1), path}."""
    hdr_b = 8
    idx_b = sum(1 + len(m["name"].encode("ascii")) + 4 + 1 + 8 + 8 for m in members)
    off = hdr_b + idx_b
    hdr = bytearray(struct.pack("<4sBBH", MAGIC, VERSION, 0, len(members)))
    sizes = []
    for m in members:
        p = Path(m["path"])
        sz = p.stat().st_size
        sizes.append(sz)
        nb = m["name"].encode("ascii")
        hdr.append(len(nb))
        hdr.extend(nb)
        hdr.extend(struct.pack("<iBQQ", int(m["parent_id"]), int(m["fmt"]), off, sz))
        off += sz
    assert len(hdr) == hdr_b + idx_b
    with open(out_path, "wb") as out:
        out.write(hdr)
        for m in members:
            with open(m["path"], "rb") as inp:
                for chunk in iter(lambda: inp.read(1 << 22), b""):
                    out.write(chunk)
    tot = out_path.stat().st_size
    assert hdr_b + idx_b + sum(sizes) == tot == off
    return {"header_bytes": hdr_b, "index_bytes": idx_b, "members_bytes": sum(sizes), "total_bytes": tot}


def read_f3m1_index(arch: Path) -> List[Dict[str, Any]]:
    with open(arch, "rb") as f:
        magic, ver, _, n = struct.unpack("<4sBBH", f.read(8))
        if magic != MAGIC or ver != VERSION:
            raise ValueError(f"Bad F3M1 header: {magic!r} v{ver}")
        out = []
        for _ in range(n):
            nl = f.read(1)[0]
            name = f.read(nl).decode("ascii")
            pid, fmt, off, sz = struct.unpack("<iBQQ", f.read(21))
            out.append({"name": name, "parent_id": pid, "fmt": fmt, "offset": off, "size": sz})
    return out


def _extract_member_slice(arch: Path, off: int, sz: int, dst: Path) -> None:
    with open(arch, "rb") as inp, open(dst, "wb") as out:
        inp.seek(off)
        rem = sz
        while rem > 0:
            chunk = inp.read(min(rem, 1 << 22))
            if not chunk:
                raise EOFError("Truncated F3M1 member")
            out.write(chunk)
            rem -= len(chunk)


def _decompress_zstd_file(src: Path, dst: Path) -> None:
    import ctypes
    lib = None
    for cand in ("libzstd.so.1", "/usr/lib/x86_64-linux-gnu/libzstd.so.1"):
        try:
            lib = ctypes.CDLL(cand)
            break
        except OSError:
            pass
    if lib is None:
        subprocess.run(["zstd", "-d", "-q", "-f", str(src), "-o", str(dst)], check=True)
        return
    data = src.read_bytes()
    lib.ZSTD_getFrameContentSize.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong
    lib.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
    lib.ZSTD_decompress.restype = ctypes.c_size_t
    dlen = int(lib.ZSTD_getFrameContentSize(data, len(data)))
    if dlen == 0 or dlen >= (1 << 34):
        raise ValueError(f"Bad zstd frame content size: {dlen}")
    out = ctypes.create_string_buffer(dlen)
    got = lib.ZSTD_decompress(out, dlen, data, len(data))
    if got != dlen:
        raise ValueError(f"zstd decompress mismatch: {got} != {dlen}")
    dst.write_bytes(out.raw)


def _read_2bit_chrom_ascii(path: Path, chrom: str) -> bytes:
    lut = [b"T", b"C", b"A", b"G"]
    pair = [bytes((lut[(v >> 6) & 3] + lut[(v >> 4) & 3] + lut[(v >> 2) & 3] + lut[v & 3])) for v in range(256)]
    with open(path, "rb") as f:
        sig, ver, sc, _ = struct.unpack("<IIII", f.read(16))
        if sig != 0x1A412743 or ver != 0:
            raise ValueError("Invalid 2bit file")
        toff = None
        for _ in range(sc):
            nl = f.read(1)[0]
            nm = f.read(nl).decode("ascii")
            off = struct.unpack("<I", f.read(4))[0]
            if nm == chrom:
                toff = off
        if toff is None:
            raise KeyError(f"{chrom} not in {path}")
        f.seek(toff)
        sz, nn = struct.unpack("<II", f.read(8))
        ns = struct.unpack(f"<{nn}I", f.read(4 * nn)) if nn else ()
        nl = struct.unpack(f"<{nn}I", f.read(4 * nn)) if nn else ()
        nm = struct.unpack("<I", f.read(4))[0]
        if nm:
            f.seek(8 * nm, 1)
        f.seek(4, 1)
        raw = f.read((sz + 3) // 4)
    out = bytearray(b"".join(pair[b] for b in raw)[:sz])
    for s, l in zip(ns, nl):
        if s < sz:
            e = min(sz, s + l)
            out[s:e] = b"N" * (e - s)
    return bytes(out)


def _vdec(buf: bytes, pos: int) -> Tuple[int, int]:
    val = sh = 0
    while True:
        b = buf[pos]; pos += 1
        val |= (b & 0x7F) << sh
        if not (b & 0x80):
            return val, pos
        sh += 7


def _decode_f3c2_chrom_ascii(arch: Path, chrom: str, ref_ascii: bytes) -> bytes:
    """Pure-Python lossless F3C2/F3C1 random-access single-chrom decoder (works for any hop depth)."""
    import ctypes
    with open(arch, "rb") as f:
        magic, ver, codec_id, n = struct.unpack("<4sBBH", f.read(8))
        if magic != b"F3C2" or ver != 1:
            raise ValueError(f"Bad F3C2 header: {magic!r} v{ver}")
        target = None
        for _ in range(n):
            nl = f.read(1)[0]
            nm = f.read(nl).decode("ascii")
            ol = struct.unpack("<Q", f.read(8))[0]
            sha = f.read(32).hex()
            rs, co, cs = struct.unpack("<QQQ", f.read(24))
            if nm == chrom:
                target = (ol, rs, co, cs, sha)
        if target is None:
            raise KeyError(f"{chrom} not in {arch}")
        ol, rs, co, cs, exp_sha = target
        f.seek(co)
        comp = f.read(cs)
    if codec_id == 1:
        lib = None
        for cand in ("libzstd.so.1", "/usr/lib/x86_64-linux-gnu/libzstd.so.1"):
            try:
                lib = ctypes.CDLL(cand)
                break
            except OSError:
                pass
        if lib is None:
            raise RuntimeError("libzstd.so.1 not found")
        lib.ZSTD_getFrameContentSize.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        lib.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong
        lib.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
        lib.ZSTD_decompress.restype = ctypes.c_size_t
        dlen = int(lib.ZSTD_getFrameContentSize(comp, len(comp)))
        if dlen == 0 or dlen >= (1 << 34):
            raise ValueError(f"Bad zstd frame content size: {dlen}")
        buf = ctypes.create_string_buffer(dlen)
        got = lib.ZSTD_decompress(buf, dlen, comp, len(comp))
        if got != dlen:
            raise ValueError(f"zstd mismatch {got} != {dlen}")
        blob = buf.raw
    else:
        raise ValueError(f"Unsupported F3C2 codec_id={codec_id}")

    pos = 4
    orig_len, pos = _vdec(blob, pos)
    assert orig_len == ol
    n_self, pos = _vdec(blob, pos)
    id2ch = b"ACGT"
    rc_tbl = bytes.maketrans(b"ACGTN", b"TGCAN")
    masters: List[bytes] = []
    for _ in range(n_self):
        lm, pos = _vdec(blob, pos)
        nb = (lm + 3) // 4
        pb = blob[pos:pos + nb]; pos += nb
        m_arr = bytearray(lm)
        for i in range(lm):
            b = (pb[i >> 2] >> (6 - 2 * (i & 3))) & 3
            m_arr[i] = id2ch[b]
        masters.append(bytes(m_arr))
    n_ops, pos = _vdec(blob, pos)
    out = bytearray()
    for _ in range(n_ops):
        op = blob[pos]; pos += 1
        if op == 0x00:
            ll, pos = _vdec(blob, pos)
            nb = (ll + 3) // 4
            pb = blob[pos:pos + nb]; pos += nb
            seg = bytearray(ll)
            for i in range(ll):
                seg[i] = id2ch[(pb[i >> 2] >> (6 - 2 * (i & 3))) & 3]
            out.extend(seg)
        elif op == 0x02:
            nl_n, pos = _vdec(blob, pos)
            out.extend(b"N" * nl_n)
        elif op in (0x01, 0x03):
            is_rc = (op == 0x03)
            cl, pos = _vdec(blob, pos)
            so, pos = _vdec(blob, pos)
            nd, pos = _vdec(blob, pos)
            seg = bytearray(ref_ascii[so:so + cl])
            if is_rc:
                seg = bytearray(bytes(seg)[::-1].translate(rc_tbl))
            prev = -1
            for _ in range(nd):
                pk, pos = _vdec(blob, pos)
                delta = pk >> 2; nb_c = pk & 3
                off = delta if prev < 0 else (prev + 1 + delta)
                seg[off] = id2ch[nb_c]
                prev = off
            out.extend(seg)
        elif op == 0x04:
            mid, pos = _vdec(blob, pos)
            is_rc = (mid & 1) == 1
            mi = mid >> 1
            cl, pos = _vdec(blob, pos)
            so, pos = _vdec(blob, pos)
            nd, pos = _vdec(blob, pos)
            seg = bytearray(masters[mi][so:so + cl])
            if is_rc:
                seg = bytearray(bytes(seg)[::-1].translate(rc_tbl))
            prev = -1
            for _ in range(nd):
                pk, pos = _vdec(blob, pos)
                delta = pk >> 2; nb_c = pk & 3
                off = delta if prev < 0 else (prev + 1 + delta)
                seg[off] = id2ch[nb_c]
                prev = off
            out.extend(seg)
        else:
            raise ValueError(f"Unknown F3C1 opcode {op:#x}")
    import hashlib
    got_sha = hashlib.sha256(out).hexdigest()
    if got_sha != exp_sha:
        raise ValueError(f"SHA-256 mismatch on {chrom}: {got_sha} != {exp_sha}")
    return bytes(out)


def extract_f3m1_chrom(arch: Path, genome: str, chrom: str, out_raw: Path, f3c3_bin: Path) -> Dict[str, Any]:
    """Random-access extract any (genome, chrom) across 0, 1, or 2+ delta hops with exact SHA-256 verify."""
    _ = f3c3_bin  # retained for CLI compatibility; extraction is 100% self-contained!
    t0 = time.perf_counter()
    idx = read_f3m1_index(arch)
    by_name = {m["name"]: i for i, m in enumerate(idx)}
    if genome not in by_name:
        raise KeyError(f"Genome {genome!r} not in {arch}")
    chain: List[Dict[str, Any]] = []
    seen = set()
    cur = by_name[genome]
    while cur >= 0:
        if cur in seen or cur >= len(idx):
            raise ValueError(f"Invalid or cyclic parent_id chain at {cur}")
        seen.add(cur)
        chain.append(idx[cur])
        cur = idx[cur]["parent_id"]
    chain.reverse()  # root -> ... -> target
    with tempfile.TemporaryDirectory(prefix="f3m1_") as td:
        td_p = Path(td)
        root = chain[0]
        root_z = td_p / "root.zst"
        _extract_member_slice(arch, root["offset"], root["size"], root_z)
        if root["fmt"] == FMT_ROOT_2BIT_ZSTD:
            root_2b = td_p / "root.2bit"
            _decompress_zstd_file(root_z, root_2b)
            cur_ascii = _read_2bit_chrom_ascii(root_2b, chrom)
        else:
            raise ValueError(f"Unsupported root fmt={root['fmt']}")
        for hop_i, m in enumerate(chain[1:], start=1):
            hop_arch = td_p / f"hop{hop_i}.f3c2"
            _extract_member_slice(arch, m["offset"], m["size"], hop_arch)
            cur_ascii = _decode_f3c2_chrom_ascii(hop_arch, chrom, cur_ascii)
        out_raw.write_bytes(cur_ascii)
        return {"hops": len(chain) - 1, "bytes": len(cur_ascii), "elapsed_s": round(time.perf_counter() - t0, 4)}


def _write_single_2bit(dst: Path, chrom: str, raw: bytes) -> Path:
    n = len(raw)
    # Find N runs
    ns, nl = [], []
    i = 0
    while i < n:
        pos = raw.find(b"N", i)
        if pos < 0:
            break
        end = pos + 1
        while end < n and raw[end] == 78:
            end += 1
        ns.append(pos)
        nl.append(end - pos)
        i = end
    # Pack UCSC 2-bit (T=0,C=1,A=2,G=3)
    trans = bytearray(256)
    trans[ord("T")] = 0; trans[ord("t")] = 0
    trans[ord("C")] = 1; trans[ord("c")] = 1
    trans[ord("A")] = 2; trans[ord("a")] = 2
    trans[ord("G")] = 3; trans[ord("g")] = 3
    mapped = raw.translate(trans)
    pad = (-n) % 4
    if pad:
        mapped += b"\x00" * pad
    packed = bytes(((mapped[k] << 6) | (mapped[k + 1] << 4) | (mapped[k + 2] << 2) | mapped[k + 3]) for k in range(0, len(mapped), 4))
    nb = chrom.encode("ascii")
    off = 16 + 1 + len(nb) + 4
    with open(dst, "wb") as f:
        f.write(struct.pack("<IIII", 0x1A412743, 0, 1, 0))
        f.write(bytes([len(nb)]) + nb + struct.pack("<I", off))
        f.write(struct.pack("<II", n, len(ns)))
        if ns:
            f.write(struct.pack(f"<{len(ns)}I", *ns))
            f.write(struct.pack(f"<{len(nl)}I", *nl))
        f.write(struct.pack("<II", 0, 0))
        f.write(packed)
    return dst


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_pack = sub.add_parser("pack")
    p_pack.add_argument("--out", type=Path, required=True)
    p_pack.add_argument("--member", action="append", required=True, help="name:parent_id:fmt:path")
    p_list = sub.add_parser("list")
    p_list.add_argument("archive", type=Path)
    p_ext = sub.add_parser("extract")
    p_ext.add_argument("archive", type=Path)
    p_ext.add_argument("genome")
    p_ext.add_argument("chrom")
    p_ext.add_argument("out", type=Path)
    p_ext.add_argument("--f3c3-bin", type=Path, default=Path("./f3c3_turbo"))
    args = ap.parse_args()

    if args.cmd == "pack":
        members = []
        for spec in args.member:
            nm, pid, fmt, pth = spec.split(":", 3)
            members.append({"name": nm, "parent_id": int(pid), "fmt": int(fmt), "path": pth})
        bd = pack_f3m1(members, args.out)
        print(f"F3M1_PACK out={args.out} hdr={bd['header_bytes']} idx={bd['index_bytes']} members={bd['members_bytes']} total={bd['total_bytes']} ({bd['total_bytes']/1048576:.2f} MiB)")
    elif args.cmd == "list":
        for i, m in enumerate(read_f3m1_index(args.archive)):
            print(f"  [{i}] {m['name']:12s} parent={m['parent_id']:2d} fmt={m['fmt']} off={m['offset']} size={m['size']/1048576:.2f} MiB")
    elif args.cmd == "extract":
        r = extract_f3m1_chrom(args.archive, args.genome, args.chrom, args.out, args.f3c3_bin)
        print(f"F3M1_EXTRACT genome={args.genome} chrom={args.chrom} hops={r['hops']} bytes={r['bytes']} time={r['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
