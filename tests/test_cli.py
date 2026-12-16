"""CLI, version, and bundled CC0-1.0 seed self-containment tests."""

from __future__ import annotations

import json

import pytest

from grassmann_lora import __version__
from grassmann_lora.cli import main as cli_main


def test_version_and_cli_subcommands(capsys: pytest.CaptureFixture[str]) -> None:
    assert __version__ == "1.0.0"

    rc_vs = cli_main(["verify-seeds"])
    out_vs = json.loads(capsys.readouterr().out)
    assert rc_vs == 0
    assert out_vs["seed_shape"] == [49, 16, 2]
    assert out_vs["lifted_gqa_shape"] == [49, 128, 16]
    assert sorted(out_vs["wall_h3_rejected_bad_seeds"]) == ["6-3-17.txt", "8-4-32.txt"]

    rc_pd = cli_main(["pack-demo", "--k", "12", "--r", "4", "--d", "32", "--r-s", "4"])
    out_pd = json.loads(capsys.readouterr().out)
    assert rc_pd == 0
    assert out_pd["max_safety_nullspace_leak"] < 1e-12

    rc_kv = cli_main(["safekv-demo"])
    out_kv = json.loads(capsys.readouterr().out)
    assert rc_kv == 0
    assert out_kv["safety_sqnr_db"] > 30.0
    assert out_kv["bytes_per_vec"] == 32

    rc_as = cli_main(["audit-summary"])
    out_as = json.loads(capsys.readouterr().out)
    assert rc_as == 0
    assert out_as["lean_negative_controls"] == 8
    assert len(out_as["bundled_cc0_seeds"]) == 6
