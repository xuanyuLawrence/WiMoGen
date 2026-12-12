"""Command line orchestration for WiMoGen.

This module deliberately does not import torch.  PyTorch is imported only in a
worker process, so a broken/slow installation cannot make ``main.py --help``
hang and Ctrl+C can always be handled by the parent process.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import json
import statistics
from pathlib import Path
import signal
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def _base_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", default="./datasss", help="dataset root")
    parser.add_argument("--out", default="resultss", help="output directory")
    parser.add_argument(
        "--model", default="cnn_transformer", help="registered network name"
    )
    parser.add_argument("--norm", default="channel_std", choices=("channel_std",))
    parser.add_argument(
        "--no-refiner",
        action="store_true",
        help="ablation model: remove output refiner",
    )
    parser.add_argument(
        "--no-physics-film-gate",
        action="store_true",
        help="ablation model: keep physics FiLM scale/shift but remove its gate",
    )
    parser.add_argument(
        "--no-filter",
        action="store_true",
        help="disable Butterworth state and Savitzky-Golay pose filtering",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="WiMoGen unified command line")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train and validate a network")
    _base_arguments(train)
    train.add_argument("--epochs", type=int, default=250)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--num-workers", type=int, default=4)
    train.add_argument("--stat-batches", type=int, default=32)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="run repeated seeds, e.g. 0 1 2, and aggregate best validation metrics",
    )

    finetune = sub.add_parser("finetune", help="fine-tune an existing checkpoint")
    _base_arguments(finetune)
    finetune.add_argument("--ckpt", required=True, help="source checkpoint (.pt)")
    finetune.add_argument("--epochs", type=int, default=50)
    finetune.add_argument("--batch-size", type=int, default=16)
    finetune.add_argument("--num-workers", type=int, default=4)
    finetune.add_argument("--seed", type=int, default=0)
    finetune.add_argument("--lr", type=float, default=3e-5)
    finetune.add_argument("--final-lr", type=float, default=3e-6)
    finetune.add_argument(
        "--freeze-encoders",
        action="store_true",
        help="freeze image, pose and state condition encoders",
    )

    for name, help_text in (
        ("infer", "generate CSI predictions"),
        ("validate", "run checkpoint validation"),
    ):
        item = sub.add_parser(name, help=help_text)
        _base_arguments(item)
        item.add_argument("--ckpt", required=True, help="checkpoint (.pt)")
        item.add_argument("--batch-size", type=int, default=4)
        item.add_argument("--steps", type=int, default=1000)
        item.add_argument("--seed", type=int, default=0)

    sub.add_parser("list-models", help="list available network families")
    sub.add_parser(
        "doctor", help="diagnose Python/PyTorch without hanging this process"
    )
    return parser


def _run_worker(command: list[str]) -> int:
    """Run a task in an interruptible child process."""
    creationflags = (
        getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
    )
    proc = subprocess.Popen(
        command,
        cwd=ROOT,
        creationflags=creationflags,
        start_new_session=(os.name != "nt"),
    )
    try:
        return proc.wait()
    except KeyboardInterrupt:
        print(
            "\n[WiMoGen] Ctrl+C received; terminating the complete worker tree...",
            file=sys.stderr,
        )
        if proc.poll() is None:
            if os.name == "nt":
                # PyTorch can be stuck inside native operator registration and
                # cannot run a Python signal handler.  taskkill /T also removes
                # DataLoader children; /F makes Ctrl+C deterministic.
                try:
                    subprocess.run(
                        ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=5,
                        check=False,
                    )
                except (OSError, subprocess.TimeoutExpired):
                    proc.kill()
            else:
                os.killpg(proc.pid, signal.SIGKILL)
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
        return 130


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def doctor(timeout: int = 30) -> int:
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    for package in ("torch", "torchvision", "torchaudio", "lpips"):
        print(f"{package}: {_package_version(package)}")
    probe = [
        sys.executable,
        "-c",
        "import torch; print('torch import: OK'); print('cuda:', torch.cuda.is_available())",
    ]
    try:
        result = subprocess.run(probe, cwd=ROOT, timeout=timeout, text=True)
    except subprocess.TimeoutExpired:
        print(f"torch import: TIMEOUT after {timeout}s", file=sys.stderr)
        print(
            "Reinstall one consistent CPU or CUDA PyTorch/torchvision build; do not mix both.",
            file=sys.stderr,
        )
        return 2
    return result.returncode


def run_pipeline(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "doctor":
        return doctor()
    if args.command == "list-models":
        # Static by design: listing must remain available when torch is broken.
        print("cnn_transformer")
        print("ablation_cnn_transformer")
        return 0

    if args.command in ("train", "finetune"):
        command = [
            sys.executable,
            str(ROOT / "DitMiniPSNR_TD.py"),
            "--mode",
            "train",
            "--model",
            args.model,
            "--norm",
            args.norm,
            "--data",
            args.data,
            "--out",
            args.out,
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--num-workers",
            str(args.num_workers),
            "--stat-batches",
            str(args.stat_batches if args.command == "train" else 1),
        ]
        if args.command == "finetune":
            command.extend(
                [
                    "--init-checkpoint",
                    args.ckpt,
                    "--lr",
                    str(args.lr),
                    "--final-lr",
                    str(args.final_lr),
                ]
            )
            if args.freeze_encoders:
                command.append("--freeze-encoders")
    else:
        command = [
            sys.executable,
            str(ROOT / "inference_cpu.py"),
            "--ckpt",
            args.ckpt,
            "--data",
            args.data,
            "--out",
            args.out,
            "--batch-size",
            str(args.batch_size),
            "--steps",
            str(args.steps),
            "--model",
            args.model,
            "--norm",
            args.norm,
        ]
    if args.no_refiner:
        command.append("--no-refiner")
    if args.no_physics_film_gate:
        command.append("--no-physics-film-gate")
    if args.no_filter:
        command.append("--no-filter")
    if args.command == "train" and args.seeds:
        if len(set(args.seeds)) != len(args.seeds):
            raise ValueError("Repeated seeds must be unique")
        output_root = Path(args.out)
        if not output_root.is_absolute():
            output_root = ROOT / output_root
        records = []
        for seed in args.seeds:
            run_out = output_root / f"seed_{seed}"
            run_command = command.copy()
            run_command[run_command.index("--out") + 1] = str(run_out)
            code = _run_worker(run_command + ["--seed", str(seed)])
            if code:
                return code
            with (run_out / "best_metrics.json").open(encoding="utf8") as handle:
                records.append(dict(seed=seed, metrics=json.load(handle)))
        metric_names = ("mse", "rmse", "mae", "r2", "ssim", "psnr", "fid")
        aggregate = {
            name: dict(
                mean=statistics.mean(r["metrics"][name] for r in records),
                std=statistics.stdev(r["metrics"][name] for r in records)
                if len(records) > 1
                else 0.0,
            )
            for name in metric_names
        }
        with (output_root / "seed_summary.json").open("w", encoding="utf8") as handle:
            json.dump(
                dict(
                    selection="best validation SSIM per seed",
                    runs=records,
                    aggregate=aggregate,
                ),
                handle,
                indent=2,
            )
        return 0
    return _run_worker(command + ["--seed", str(args.seed)])


if __name__ == "__main__":
    raise SystemExit(run_pipeline())
