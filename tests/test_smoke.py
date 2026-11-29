import json
import subprocess
import sys

import pytest
import torch

from spectralens import __version__, cli
from spectralens.cli import WRAPPED, main
from spectralens.models import build_model
from spectralens.utils import pick_device, seed_everything


def test_version():
    assert __version__.count(".") == 2


def test_info_runs(capsys):
    assert main(["info"]) == 0
    assert "spectralens" in capsys.readouterr().out


def test_seed_is_reproducible():
    seed_everything(123)
    a = torch.randn(4)
    seed_everything(123)
    b = torch.randn(4)
    assert torch.equal(a, b)


def test_pick_device_explicit():
    assert pick_device("cpu").type == "cpu"


# ---- single `spectralens` entry point ----


def test_help_lists_every_command(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for command in ("info", "data", *WRAPPED):
        assert command in out


@pytest.mark.parametrize("command", sorted(WRAPPED))
def test_wrapped_commands_forward_args_untouched(command, monkeypatch):
    # swap the script's main for a recorder: checks the CLI's wiring without running anything
    import importlib

    module = importlib.import_module(WRAPPED[command][0])
    seen = []
    monkeypatch.setattr(module, "main", lambda argv: seen.append(argv))
    forwarded = ["--run", "x", "model=cnn", "--epochs", "last"]  # flags and Hydra-style mixed
    assert main([command, *forwarded]) == 0
    assert seen == [forwarded]


def test_wrapped_command_exit_codes(monkeypatch, capsys):
    import spectralens.spectra as spectra_cli

    # the script's own argparse errors become a non-zero return code instead of SystemExit
    assert main(["spectra", "--no-such-flag"]) == 2
    assert "unrecognized arguments" in capsys.readouterr().err
    assert main(["spectra", "--help"]) == 0
    assert "--checkpoints" in capsys.readouterr().out

    monkeypatch.setattr(spectra_cli, "main", lambda argv: sys.exit("boom"))
    assert main(["spectra"]) == 1  # non-int SystemExit payload


def test_train_help_does_not_reach_hydra(capsys):
    assert main(["train", "--help"]) == 0
    assert "spectralens.train" in capsys.readouterr().out


def test_spectra_through_the_cli_on_a_tiny_checkpoint(tmp_path, capsys):
    # real run, no training: a random-init CNN saved in the same format as train.py's checkpoints
    run = "cnn-eurosat-s0"
    model = build_model("cnn", 10, 64)
    run_dir = tmp_path / "checkpoints" / run
    run_dir.mkdir(parents=True)
    ckpt = {"epoch": 0, "model": "cnn", "data": "eurosat", "val_accuracy": 0.1}
    torch.save({**ckpt, "state_dict": model.state_dict()}, run_dir / "epoch_000.pt")

    out = tmp_path / "reports"
    args = ["spectra", "--checkpoints", str(tmp_path / "checkpoints"), "--run", run]
    assert main([*args, "--out", str(out)]) == 0
    report = json.loads((out / "spectra" / f"{run}.json").read_text())
    assert [e["epoch"] for e in report["epochs"]] == [0]
    assert (out / "figures" / "spectra_eurosat.png").stat().st_size > 0
    assert run in capsys.readouterr().out


def test_python_dash_m_entry_point():
    # the installed console script is just `spectralens.cli:main`; `-m` goes through __main__
    proc = subprocess.run(
        [sys.executable, "-m", "spectralens", "--version"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip() == __version__


def test_no_command_prints_help(capsys):
    assert cli.main([]) == 0
    assert "usage: spectralens" in capsys.readouterr().out
