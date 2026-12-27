"""Recompute every model output in a separate directory. Run inside uv's gpu group."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ("q4", "q06", "olmo")


def jobs():
    for name in MODELS:
        yield "experiment.py", name
    yield ("gallery.py",)
    yield ("ratings.py",)
    for name in MODELS:
        yield "slots.py", name
    yield ("letters.py",)
    yield "ratings.py", "--letters"
    for script in ("direct.py", "axes.py"):
        for name in MODELS:
            yield script, name
    yield ("fresh.py",)
    yield "fresh.py", "--rate"
    for name in MODELS:
        yield "relay.py", name
    for name in ("q06", "olmo"):
        yield "pairs.py", name
    for name in MODELS:
        yield "pulse.py", name
    yield ("analyze.py",)


def commands(output):
    for job in jobs():
        yield [
            "uv",
            "run",
            "--frozen",
            "--only-group",
            "gpu",
            "python",
            "-u",
            *job,
            "--output",
            str(output),
        ]


def main(output, dry_run):
    output = output.resolve()
    if output == ROOT / "data" or (ROOT / "data") in output.parents:
        raise ValueError("Choose a new output directory outside the archive.")
    if not dry_run:
        output.mkdir(exist_ok=False, parents=True)
    env = dict(
        os.environ,
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="2",
        HF_HUB_DISABLE_TELEMETRY="1",
        DO_NOT_TRACK="1",
    )
    for cmd in commands(output):
        print(*cmd, flush=True)
        if not dry_run:
            subprocess.run(cmd, check=True, cwd=ROOT, env=env)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--output", type=Path, default=Path("replication"))
    args.add_argument("--dry-run", action="store_true")
    opts = args.parse_args()
    main(opts.output, opts.dry_run)
