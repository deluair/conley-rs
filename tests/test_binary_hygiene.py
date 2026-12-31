"""Binary hygiene, full-disassembly reg-31 safety, NEON verification, codesign, Rust purity, and zero-leak tests."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
ARM_BIN = ROOT / "build" / "silicon_conley"
MANIFEST_PATH = ROOT / "data" / "manifest.json"
MAX_BINARY_BYTES = 65_536
ALLOWED_DYLIBS = ([], ["/usr/lib/libSystem.B.dylib"])

PRIVATE_PATH_RE = re.compile(r"/Users/[A-Za-z0-9_.-]+|/Volumes/[A-Za-z0-9_.-]+")
EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
PRIVATE_USER_RE = re.compile(
    r"\b(ratna|mddeluairhossen|dulalm[45]|macmini|agentbox[23]?)\b", re.IGNORECASE
)
TEXT_SUFFIXES = {".py", ".c", ".h", ".rs", ".sh", ".md", ".json", ".toml", ".txt", ".csv"}

FORBIDDEN_REG31_PATTERNS = [
    re.compile(r"\b(add|sub|adds|subs|orr|and|eor)\s+x\d+,\s*x\d+,\s*xzr\b"),
    re.compile(r"\bmov\s+x\d+,\s*xzr\b"),
    re.compile(r"\b(add|adds|orr|and|eor)\s+x\d+,\s*xzr,\s*x\d+\b"),
]


def test_binary_exists_and_size_budget() -> None:
    assert ARM_BIN.is_file(), f"Missing ARM64 binary: {ARM_BIN}"
    size = ARM_BIN.stat().st_size
    assert 4096 <= size <= MAX_BINARY_BYTES, f"Binary size {size} exceeds {MAX_BINARY_BYTES} B budget"


def test_binary_byte_reproducible() -> None:
    assert ARM_BIN.is_file(), f"Missing ARM64 binary: {ARM_BIN}"
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        tmp_path = pathlib.Path(tf.name)
    try:
        subprocess.run(
            ["python3", str(ROOT / "silicon" / "kernel_conley.py"), "--out", str(tmp_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        assert tmp_path.read_bytes() == ARM_BIN.read_bytes(), "Re-emitted binary differs byte-for-byte"
    finally:
        tmp_path.unlink(missing_ok=True)


def test_zero_external_symbols_nm_u() -> None:
    proc = subprocess.run(["nm", "-u", str(ARM_BIN)], capture_output=True, text=True, check=False)
    assert proc.stdout.strip() == "", f"Unexpected undefined external symbols:\n{proc.stdout}"


def test_allowed_dylibs_only() -> None:
    proc = subprocess.run(["otool", "-L", str(ARM_BIN)], capture_output=True, text=True, check=True)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    deps = [ln.split(" (", 1)[0] for ln in lines[1:]]
    assert deps in ALLOWED_DYLIBS, f"Unexpected linked libraries: {deps}"


def test_valid_codesign() -> None:
    proc = subprocess.run(["codesign", "-vvv", str(ARM_BIN)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"codesign -vvv failed:\n{proc.stdout}\n{proc.stderr}"


def test_neon_opcodes_and_full_disassembly_reg31_hygiene() -> None:
    dis = subprocess.check_output(["otool", "-tvj", str(ARM_BIN)], text=True)
    lines = dis.splitlines()

    neon_2d = [ln for ln in lines if ".2d" in ln]
    neon_fma = [ln for ln in lines if re.search(r"\b(fmla|fmls)\.2d\b", ln)]
    eor_16b = [ln for ln in lines if re.search(r"\beor\b.*\.16b\b", ln)]
    movi_2d = [ln for ln in lines if re.search(r"\bmovi\.2d\b", ln)]
    svc_lines = [ln for ln in lines if "svc" in ln and "0x80" in ln]
    cntvct_lines = [ln for ln in lines if "CNTVCT_EL0" in ln or "cntvct_el0" in ln]

    assert len(neon_2d) >= 25, f"Expected >= 25 NEON .2d opcodes, found {len(neon_2d)}"
    assert len(neon_fma) >= 8, f"Expected >= 8 NEON fmla/fmls.2d opcodes, found {len(neon_fma)}"
    assert len(movi_2d) >= 4, f"Expected >= 4 movi.2d zeroing opcodes, found {len(movi_2d)}"
    assert len(eor_16b) == 0, f"Forbidden eor.16b instructions found: {eor_16b}"
    assert len(svc_lines) >= 4, f"Expected direct XNU svc #0x80 syscalls, found {len(svc_lines)}"
    assert len(cntvct_lines) >= 2, f"Expected CNTVCT_EL0 timing reads, found {len(cntvct_lines)}"

    insn_lines = [ln for ln in lines if re.match(r"^[0-9a-f]{16}\t", ln)]
    assert len(insn_lines) >= 1000, f"Unexpectedly short disassembly: {len(insn_lines)} instructions"

    bad_reg31 = []
    for ln in insn_lines:
        for pat in FORBIDDEN_REG31_PATTERNS:
            if pat.search(ln):
                bad_reg31.append(ln)
                break
    assert not bad_reg31, "Detected forbidden register-31 (SP/XZR) bug:\n" + "\n".join(bad_reg31)


def test_manifest_sha256_receipts_match() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    files = manifest.get("files", [])
    assert files, "Manifest contains no files"
    for entry in files:
        target = ROOT / entry["file"]
        assert target.is_file(), f"Missing manifest file: {target}"
        raw = target.read_bytes()
        assert len(raw) == entry["size_bytes"]
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"]


def test_rust_core_purity_and_zero_leaks() -> None:
    assert not (ROOT / ".github" / "workflows").exists(), ".github/workflows must not exist"
    core_lib = (ROOT / "crates" / "conley-core" / "src" / "lib.rs").read_text(encoding="utf-8")
    assert "#![forbid(unsafe_code)]" in core_lib
    assert "#![warn(missing_docs)]" in core_lib

    core_toml = (ROOT / "crates" / "conley-core" / "Cargo.toml").read_text(encoding="utf-8")
    deps_section = core_toml.split("[dependencies]", 1)[1].strip()
    assert deps_section == "", f"conley-core must have zero external dependencies, got:\n{deps_section}"

    for rs in (ROOT / "crates" / "conley-core" / "src").rglob("*.rs"):
        txt = rs.read_text(encoding="utf-8")
        for forbidden in (".unwrap(", ".expect(", "panic!(", "todo!(", "unimplemented!(", "unsafe "):
            assert forbidden not in txt, f"Forbidden token {forbidden!r} in {rs}"

    leaks = []
    self_rel = pathlib.Path("tests/test_binary_hygiene.py")
    runner_files = {".prompt.txt", ".run.log", ".runner.sh", ".status", ".events.jsonl", ".last.md"}
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if any(
            part in {".git", "target", "__pycache__", ".venv", ".pytest_cache", ".ruff_cache", "build"}
            for part in rel.parts
        ):
            continue
        if p.name in runner_files or p.name.endswith(".DONE"):
            continue
        if p.suffix.lower() not in TEXT_SUFFIXES:
            continue
        if rel == self_rel:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for label, pat in (
            ("private-path", PRIVATE_PATH_RE),
            ("email", EMAIL_RE),
            ("private-user", PRIVATE_USER_RE),
        ):
            for m in pat.finditer(txt):
                leaks.append(f"{rel} [{label}]: {m.group(0)}")
    assert not leaks, "Found private leaks:\n" + "\n".join(leaks)
