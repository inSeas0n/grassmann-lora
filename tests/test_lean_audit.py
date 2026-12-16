"""Lean 4.37.0 Positive Proof & Negative Control Audit Suite (Wall H2)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
LEAN_DIR = REPO_ROOT / "lean"
NEG_DIR = LEAN_DIR / "neg"

POSITIVE_FILES = [
    "KroneckerGrassmannLift.lean",
    "GeodesicTrustRegion.lean",
    "FiberedSafetyNullspace.lean",
    "CayleyAndByteAccounting.lean",
]

NEGATIVE_FILES = [
    "neg_overcomplete_zero_overlap.lean",
    "neg_rankin_ceiling_violated.lean",
    "neg_dim_intersection_sub1_spec.lean",
    "neg_gtr_radius_too_large.lean",
    "neg_unprojected_safety_leak.lean",
    "neg_kv_cross_leak_nonorth.lean",
    "neg_free_safety_fiber_bits.lean",
    "neg_kronecker_unscaled_chordal.lean",
]

ALLOWED_AXIOMS = {"propext", "Quot.sound"}
FORBIDDEN_SOURCE_PATTERNS = [
    (r"\bimport\s+Mathlib\b", "Mathlib import forbidden (Wall H2)"),
    (r"\bsorry\b", "sorry forbidden (Wall H2)"),
    (r"\bnative_decide\b", "native_decide forbidden (Wall H2)"),
    (r"\bLean\.ofReduceBool\b", "Lean.ofReduceBool forbidden (Wall H2)"),
    (r"^\s*axiom\s+", "custom axiom declaration forbidden (Wall H2)"),
    (r"\bgrind\b", "grind tactic forbidden (Wall H2)"),
]


def _resolve_lean_exe() -> str:
    exe_name = "lean.exe" if sys.platform == "win32" else "lean"
    tc_bin = Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.37.0" / "bin" / exe_name
    if tc_bin.is_file():
        return str(tc_bin)
    found = shutil.which("lean")
    if found:
        return found
    elan_shim = Path.home() / ".elan" / "bin" / exe_name
    if elan_shim.is_file():
        return str(elan_shim)
    pytest.skip("Lean 4.37.0 binary not available in PATH or ~/.elan")


def _strip_lean_comments(source: str) -> str:
    # Remove block comments /- ... -/ and line comments -- ...
    no_block = re.sub(r"/-.*?-/", "", source, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def _parse_axiom_lines(output: str) -> list[tuple[str, set[str]]]:
    reports: list[tuple[str, set[str]]] = []
    for line in output.splitlines():
        m_none = re.search(r"'([^']+)' does not depend on any axioms", line)
        if m_none:
            reports.append((m_none.group(1), set()))
            continue
        m_dep = re.search(r"'([^']+)' depends on axioms: \[([^\]]*)\]", line)
        if m_dep:
            raw = m_dep.group(2).strip()
            axioms = {tok.strip() for tok in raw.split(",") if tok.strip()} if raw else set()
            reports.append((m_dep.group(1), axioms))
    return reports


@pytest.mark.parametrize("filename", POSITIVE_FILES)
def test_lean_positive_module_clean(filename: str) -> None:
    """Every positive Lean 4.37.0 file must compile cleanly with strictly allowed axioms."""
    lean_exe = _resolve_lean_exe()
    path = LEAN_DIR / filename
    assert path.is_file(), f"Missing Lean module: {path}"

    # 1. Source hygiene scan (ignoring comments)
    code_only = _strip_lean_comments(path.read_text(encoding="utf-8"))
    for pattern, reason in FORBIDDEN_SOURCE_PATTERNS:
        assert re.search(pattern, code_only, flags=re.MULTILINE) is None, (
            f"{filename} violated source hygiene: {reason}"
        )

    # 2. Standalone kernel check under strict warning-as-error flags
    proc = subprocess.run(
        [lean_exe, "-D", "warningAsError=true", "-D", "warn.sorry=true", str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=int(os.environ.get("GRASSMANN_LEAN_TIMEOUT", "180")),
        check=False,
    )
    combined = f"{proc.stdout}\n{proc.stderr}"
    assert proc.returncode == 0, f"Lean failed on {filename} (rc={proc.returncode}):\n{combined}"

    # 3. Audit every #print axioms line: strictly subset of {propext, Quot.sound}
    axiom_reports = _parse_axiom_lines(combined)
    assert len(axiom_reports) >= 4, f"Expected #print axioms reports in {filename}, got {combined}"
    for thm_name, axioms in axiom_reports:
        disallowed = axioms - ALLOWED_AXIOMS
        assert not disallowed, (
            f"Wall H2 violation in {filename}: {thm_name} uses disallowed axioms {disallowed}"
        )


def test_lean_negative_controls_catalog_complete() -> None:
    """Exactly 8 mandatory negative control files exist in lean/neg/."""
    found = sorted(p.name for p in NEG_DIR.glob("*.lean"))
    assert found == sorted(NEGATIVE_FILES)


@pytest.mark.parametrize("filename", NEGATIVE_FILES)
def test_lean_negative_control_fails_elaboration(filename: str) -> None:
    """Every negative control must exit rc=1 on genuine decide/tactic refutation."""
    lean_exe = _resolve_lean_exe()
    path = NEG_DIR / filename
    assert path.is_file(), f"Missing negative control: {path}"

    proc = subprocess.run(
        [lean_exe, "-D", "warningAsError=true", "-D", "warn.sorry=true", str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    combined = f"{proc.stdout}\n{proc.stderr}"
    assert proc.returncode == 1, (
        f"Negative control {filename} must exit rc=1, got rc={proc.returncode}:\n{combined}"
    )
    assert "Tactic `decide` proved that the proposition" in combined, (
        f"Negative control {filename} did not fail on expected tactic refutation:\n{combined}"
    )
