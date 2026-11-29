"""Command line entry point (``spectralens`` or ``python -m spectralens``).

One front door for the whole project::

    spectralens info
    spectralens data eurosat --download
    spectralens train model=cnn data=eurosat epochs=30
    spectralens spectra --run cnn-eurosat-s0
    spectralens hessian --run cnn-eurosat-s0 --epochs last
    spectralens compress --run cnn-eurosat-s0 --energies 0.9

``info`` and ``data`` live in this file. ``train``, ``spectra``, ``hessian`` and ``compress``
are thin wrappers: everything after the command name is handed unchanged to the existing
script's own ``main`` (same flags and Hydra overrides as ``python -m spectralens.<script>``),
so there is a single place that knows how each experiment is configured.
"""

from __future__ import annotations

import argparse
import importlib
import os
import platform

import torch

from spectralens import __version__
from spectralens.utils import pick_device

# command -> (module with a main(argv) function, one-line help). Imported lazily: pulling in
# hydra / mlflow / matplotlib for `spectralens info` would make the CLI slow to start.
WRAPPED = {
    "train": ("spectralens.train", "train models (Hydra overrides, e.g. model=cnn data=eurosat)"),
    "spectra": ("spectralens.spectra", "weight spectra across the saved checkpoints"),
    "hessian": ("spectralens.hessian", "Hessian curvature across the saved checkpoints"),
    "compress": ("spectralens.compress.run", "low-rank compression sweep + layer sensitivity"),
}


def _info() -> int:
    """Print versions and the device experiments would run on."""
    device = pick_device()
    print(f"spectralens {__version__}")
    print(f"python      {platform.python_version()}")
    print(f"torch       {torch.__version__} (cuda {torch.version.cuda or 'none'})")
    print(f"device      {device}")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        print(f"gpu         {props.name}, {props.total_memory / 2**30:.1f} GiB")
    return 0


def _data(name: str, root: str, download: bool, seed: int) -> int:
    """Build the splits once (downloads if asked) and print sizes, class balance and stats."""
    import time

    import numpy as np

    from spectralens.data import build_datasets, make_loaders
    from spectralens.data.datasets import labels_of

    t0 = time.perf_counter()
    splits = build_datasets(name, root, seed=seed, download=download)
    print(f"{name}: built in {time.perf_counter() - t0:.1f}s")
    for split_name in ("train", "val", "test"):
        part = getattr(splits, split_name)
        counts = np.bincount(labels_of(part.base)[part.indices])
        print(f"  {split_name:5s} {len(part):6d} samples, per class {counts.min()}-{counts.max()}")
    print(f"  mean {[round(m, 4) for m in splits.mean]}")
    print(f"  std  {[round(s, 4) for s in splits.std]}")

    # one pass over the train loader to see if data loading will be a bottleneck
    loader = make_loaders(splits, batch_size=256, num_workers=0, seed=seed)["train"]
    t0 = time.perf_counter()
    n = sum(x.shape[0] for x, _ in loader)
    print(f"  train epoch (1 worker): {n / (time.perf_counter() - t0):.0f} images/s")
    return 0


def _run_wrapped(command: str, rest: list[str]) -> int:
    """Forward ``rest`` to the experiment script behind ``command`` and return an exit code."""
    module_name, _ = WRAPPED[command]
    module = importlib.import_module(module_name)
    # Hydra overrides are plain `key=value` strings, so `--help` would be parsed as an override
    # and fail; show the script's docstring ourselves for train
    if command == "train" and any(a in ("-h", "--help") for a in rest):
        print(module.__doc__)
        return 0
    try:
        module.main(rest)
    except SystemExit as exc:  # argparse --help / usage errors inside the script
        # chuyển SystemExit thành exit code để main() luôn trả về int (dễ test hơn)
        if exc.code is None:
            return 0
        return exc.code if isinstance(exc.code, int) else 1
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the ``spectralens`` command line; returns the process exit code."""
    if argv is None:
        import sys

        argv = sys.argv[1:]

    # Wrapped commands are dispatched before argparse sees anything: their options (and Hydra's
    # key=value overrides) belong to the script, and argparse's REMAINDER is flaky when the
    # first forwarded token is an option like `--run`
    if argv and argv[0] in WRAPPED:
        return _run_wrapped(argv[0], argv[1:])

    parser = argparse.ArgumentParser(
        prog="spectralens",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,  # giữ nguyên format ví dụ
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("info", help="show versions and the selected device")
    data = sub.add_parser("data", help="build dataset splits and print their statistics")
    data.add_argument("name", choices=["eurosat", "cifar10"])
    data.add_argument("--root", default=os.environ.get("SPECTRALENS_DATA", "data"))
    data.add_argument("--download", action="store_true")
    data.add_argument("--seed", type=int, default=0)
    # registered only so they show up in `spectralens --help`; see the dispatch above
    for name, (_, text) in WRAPPED.items():
        sub.add_parser(name, help=text, add_help=False)

    args = parser.parse_args(argv)
    if args.command == "info":
        return _info()
    if args.command == "data":
        return _data(args.name, args.root, args.download, args.seed)
    parser.print_help()
    return 0
