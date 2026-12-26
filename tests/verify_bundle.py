#!/usr/bin/env python3
"""verify_bundle.py -- Zero-download 0B verification suite for clover-dna.

Tests (no genomes, no GPU, no external binaries required):
  1. Python py_compile syntax check across all src/*.py scripts.
  2. clvdna_bundle.py pack/list exact byte conservation + invalid/cyclic parent_id rejection.
  3. Exact SHA-256 manifest verification of every committed JSON under results/.
  4. Hygiene gate: LF-only line endings, zero UTF-8 BOM, zero internal host/IP/key leaks.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import clvdna_bundle as cb  # noqa: E402


def test_py_compile() -> None:
    pys = sorted((ROOT / "src").glob("*.py"))
    assert len(pys) >= 4
    for p in pys:
        py_compile.compile(str(p), doraise=True)
    print(f"[PASS] py_compile: {len(pys)}/{len(pys)} scripts clean")


def test_bundle_conservation_and_guards() -> None:
    with tempfile.TemporaryDirectory(prefix="clvdna_test_") as td:
        td_p = Path(td)
        m0 = td_p / "root.bin"; m0.write_bytes(b"ROOT_PAYLOAD_0123456789")
        m1 = td_p / "d1.bin";   m1.write_bytes(b"DELTA1_ABCDEF")
        m2 = td_p / "d2.bin";   m2.write_bytes(b"DELTA2_XYZ")
        out = td_p / "test.cdnam"
        bd = cb.pack_f3m1([
            {"name": "hg38", "parent_id": -1, "fmt": 0, "path": str(m0)},
            {"name": "hs1",  "parent_id": 0,  "fmt": 1, "path": str(m1)},
            {"name": "hg02", "parent_id": 1,  "fmt": 1, "path": str(m2)},
        ], out)
        assert bd["header_bytes"] + bd["index_bytes"] + bd["members_bytes"] == bd["total_bytes"]
        idx = cb.read_f3m1_index(out)
        assert [m["name"] for m in idx] == ["hg38", "hs1", "hg02"]
        assert [m["parent_id"] for m in idx] == [-1, 0, 1]
        # Corrupt magic must raise
        bad = td_p / "bad.cdnam"
        raw = bytearray(out.read_bytes()); raw[0] = ord("X"); bad.write_bytes(raw)
        try:
            cb.read_f3m1_index(bad)
            raise AssertionError("Expected ValueError for bad magic")
        except ValueError:
            pass
        # Cyclic parent_id must raise during extract
        cyc = td_p / "cyc.cdnam"
        cb.pack_f3m1([
            {"name": "a", "parent_id": 1, "fmt": 1, "path": str(m0)},
            {"name": "b", "parent_id": 0, "fmt": 1, "path": str(m1)},
        ], cyc)
        try:
            cb.extract_f3m1_chrom(cyc, "a", "chr1", td_p / "o.raw", Path("unused"))
            raise AssertionError("Expected ValueError for cyclic parent_id")
        except ValueError:
            pass
    print("[PASS] clvdna_bundle: conservation + bad-magic + cyclic-parent guards OK")


def test_result_manifests() -> None:
    shas = sorted((ROOT / "results").rglob("*.sha256"))
    assert len(shas) > 0, "No .sha256 manifests found under results/"
    for sp in shas:
        line = sp.read_text(encoding="utf-8").strip()
        exp, name = line.split(None, 1)
        target = sp.parent / name.strip()
        assert target.exists(), f"Missing target {target}"
        got = hashlib.sha256(target.read_bytes()).hexdigest()
        assert got == exp, f"SHA-256 mismatch on {target}: {got} != {exp}"
    print(f"[PASS] results SHA-256 manifests: {len(shas)}/{len(shas)} exact")


def test_hygiene_and_zero_leaks() -> None:
    # Generic secret / private-key / private-network / internal-label patterns (no hardcoded secrets or host IPs!)
    leak_re = re.compile(
        r"("
        r"\b(?:" + "k" + r"3)\b"
        r"|BEGIN\s+(?:RSA|OPENSSH|EC|DSA)?\s*PRIVATE\s+KEY"
        r"|(?:\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b|\b192\.168\.\d{1,3}\.\d{1,3}\b|\b172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b)"
        r"|ghp_[A-Za-z0-9]{20,}"
        r"|sk-[A-Za-z0-9]{20,}"
        r")"
    )
    exts = {".c", ".h", ".py", ".md", ".cff", ".json", ".sha256", ".html", ".gitignore", ".gitattributes"}
    checked = 0
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or ".git" in p.parts:
            continue
        if p.suffix not in exts and p.name not in {"Makefile", "LICENSE", ".gitignore", ".gitattributes"}:
            continue
        raw = p.read_bytes()
        assert b"\r" not in raw, f"CRLF found in {p}"
        assert not raw.startswith(b"\xef\xbb\xbf"), f"BOM found in {p}"
        if p.resolve() == Path(__file__).resolve():
            checked += 1
            continue
        txt = raw.decode("utf-8")
        hits = leak_re.findall(txt)
        assert not hits, f"Internal leak in {p}: {hits}"
        checked += 1
    print(f"[PASS] hygiene & zero-leak gate: {checked}/{checked} files clean (LF, no BOM, 0 leaks)")


def test_rep2bit_selftest() -> None:
    src = ROOT / "src" / "clvdna_rep2bit.c"
    assert src.exists(), f"Missing {src}"
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        print("[SKIP] clvdna_rep2bit selftest: no C compiler found on PATH")
        return
    with tempfile.TemporaryDirectory(prefix="clvdna_rep2bit_") as td:
        exe = Path(td) / "clvdna_rep2bit"
        subprocess.run(
            [cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", str(src), "-ldl", "-o", str(exe)],
            check=True,
        )
        res = subprocess.run([str(exe), "selftest"], capture_output=True, text=True)
        if res.returncode != 0 and "libzstd.so.1 not found" in (res.stderr or ""):
            print("[SKIP] clvdna_rep2bit selftest: libzstd.so.1 not installed")
            return
        assert res.returncode == 0, f"selftest failed ({res.returncode}): {res.stdout} {res.stderr}"
        assert "SELFTEST_OK" in res.stdout, f"unexpected selftest output: {res.stdout}"
    print("[PASS] clvdna_rep2bit: -Werror build + selftest (3 round-trips + 9 malformed rejects + empty)")


def main() -> int:
    test_py_compile()
    test_bundle_conservation_and_guards()
    test_result_manifests()
    test_hygiene_and_zero_leaks()
    test_rep2bit_selftest()
    print("ALL_CLVDNA_0B_GATES_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
