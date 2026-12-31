#!/usr/bin/env bash
unset PYTHONOPTIMIZE
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[Gate 1/6] Checking zero .github/workflows & hosted CI cost guard..."
if [[ -d ".github/workflows" ]]; then
    echo "ERROR: .github/workflows must not exist (CI is strictly local)." >&2
    exit 1
fi
if [[ -x "$HOME/dotfiles/bin/gh-actions-cost-guard" ]]; then
    "$HOME/dotfiles/bin/gh-actions-cost-guard" .
else
    echo "BILLABLE: none"
fi

echo "[Gate 2/6] Running zero-leakage scan..."
python3 - <<'EOF'
import pathlib
import re
import sys

root = pathlib.Path(".")
p_users = chr(47) + "Us" + "ers" + chr(47) + "[A-Za-z0-9_.-]+"
p_vols = chr(47) + "Vol" + "umes" + chr(47) + "[A-Za-z0-9_.-]+"
private_path_re = re.compile(p_users + "|" + p_vols)
email_re = re.compile(
    r"\b[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
u1 = "rat" + "na"
u2 = "mddeluair" + "hossen"
u3 = "dulal" + "m[45]"
u4 = "mac" + "mini"
u5 = "agent" + "box[23]?"
private_user_re = re.compile(r"\b(" + "|".join((u1, u2, u3, u4, u5)) + r")\b", re.IGNORECASE)
text_suffixes = {".py", ".c", ".h", ".rs", ".sh", ".md", ".json", ".toml", ".txt", ".csv", ".do"}
skip_dirs = {".git", "target", "__pycache__", ".venv", ".pytest_cache", ".ruff_cache", "build"}
runner_files = {".prompt.txt", ".run.log", ".runner.sh", ".status", ".events.jsonl", ".last.md"}
hygiene_test = pathlib.Path("tests/test_binary_hygiene.py")

leaks = []
for p in root.rglob("*"):
    if not p.is_file():
        continue
    rel = p.relative_to(root)
    if any(part in skip_dirs for part in rel.parts):
        continue
    if p.name in runner_files or p.name.endswith(".DONE"):
        continue
    if p.suffix.lower() not in text_suffixes or rel == hygiene_test:
        continue
    txt = p.read_text(encoding="utf-8", errors="ignore")
    for label, pat in (("path", private_path_re), ("email", email_re), ("user", private_user_re)):
        for m in pat.finditer(txt):
            leaks.append(f"{rel} [{label}]: {m.group(0)}")
if leaks:
    print("ERROR: Private leaks detected:\n" + "\n".join(leaks), file=sys.stderr)
    sys.exit(1)
print("  PASS: zero private leaks")
EOF

echo "[Gate 3/6] Rust fmt, clippy (-D warnings), and release tests..."
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release

echo "[Gate 4/6] Silicon ARM64+NEON emission, byte-repro, symmetric C -O3 baseline, and real-data manifest..."
mkdir -p build
PYTHONPATH=. python3 silicon/kernel_conley.py
TMP_ARM="$(mktemp /tmp/silicon_conley_repro.XXXXXX)"
trap 'rm -f "$TMP_ARM"' EXIT
PYTHONPATH=. python3 silicon/kernel_conley.py --out "$TMP_ARM" >/dev/null
cmp -s build/silicon_conley "$TMP_ARM" || {
    echo "ERROR: build/silicon_conley is not byte-reproducible" >&2
    exit 1
}
rm -f "$TMP_ARM"
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/conley.c -lm -o build/c_conley
if [[ -x "/tmp/sota-venv/bin/python" ]]; then
    PY_BENCH="/tmp/sota-venv/bin/python"
else
    PY_BENCH="python3"
fi
"$PY_BENCH" data/generate_data.py --build-real-bins --check
test -f data/MANIFEST.md

echo "[Gate 5/6] Python lint (ruff) and pytest (binary hygiene + real-data & R parity)..."
uvx ruff check silicon/ baselines/ tests/ benchmarks/ data/
PYTHONPATH=. uv run --with pytest,numpy pytest -q tests/

echo "[Gate 6/6] Live multi-engine real-data benchmark & parity check against benchmarks/results.json..."
if [[ -x "/tmp/sota-venv/bin/python" ]]; then
    PYTHONPATH=. /tmp/sota-venv/bin/python benchmarks/run_benchmarks.py --check
else
    PYTHONPATH=. uv run --with numpy,scipy python3 benchmarks/run_benchmarks.py --check
fi

echo "ALL 6 GATES PASSED."
