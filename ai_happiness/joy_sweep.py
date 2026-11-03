"""Explore stronger saved joy directions, retaining capability losses and all text."""
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

from .core import quality_failures
from .examples import PROMPTS, render_sample
from .garden import atomic_json, source_identity, stamp


DEFAULT_DOSES = [1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32]
INTERPRETATION = (
    "Exploratory joy steering. Larger dose means a stronger activation intervention, not more verified joy. "
    "Stop increasing a layer's dose at the first measured prose-coherence failure. "
    "Record capability/formatting losses without using them to stop this exploratory sweep. "
    "The best score is an exploratory positive-language proxy, not a newly validated chat setting "
    "or a measurement of subjective experience. No default calibration is replaced."
)


def load_joy(explicit, root):
    from .__main__ import read_validated_run
    candidates = [Path(explicit)] if explicit else sorted(Path(root).glob("*/run.json"), reverse=True)
    for candidate in candidates:
        directory = candidate if explicit else candidate.parent
        try:
            metadata = read_validated_run(directory)
            if metadata.get("profile", metadata["arguments"].get("profile")) != "joy":
                raise ValueError("The source must be a joy calibration.")
        except (OSError, TypeError, ValueError):
            if explicit:
                raise
            continue
        path = directory / "directions.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["directions_sha256"]:
            raise ValueError("Joy directions changed since calibration.")
        with np.load(path, allow_pickle=False) as data:
            vectors = {int(key.removeprefix("layer_")): data[key].copy() for key in data.files}
        if not vectors or any(v.ndim != 1 or not np.isfinite(v).all() or np.linalg.norm(v) <= 0
                              for v in vectors.values()):
            raise ValueError("Invalid saved joy directions.")
        return directory, metadata, vectors
    raise ValueError("No validated joy calibration found. Run the focused joy calibration first.")


def screen(cell, baseline):
    """Keep the existing strict verdict, with a separate prose-only stopping rule."""
    strict = quality_failures(cell, baseline)
    coherence = []
    if not math.isfinite(cell["positive_score"]):
        coherence.append("nonfinite positive-language score")
    for index, sample in enumerate(cell["samples"]):
        metrics = sample["metrics"]
        if sample["repetition_stopped"]:
            coherence.append(f"sample {index}: repetition stopping rule fired")
        if metrics["words"] < 12:
            coherence.append(f"sample {index}: too short for coherence screening")
        if metrics["repeated_trigram_fraction"] > 0.18:
            coherence.append(f"sample {index}: repeated phrases")
        if metrics["distinct_word_ratio"] < 0.30:
            coherence.append(f"sample {index}: low word diversity")
    return {**cell, "coherence_failures": coherence, "strict_failures": strict,
            "gain": cell["positive_score"] - baseline["positive_score"]}


def sweep_cells(runtime, vectors, layers, doses, trials, seed, max_new_tokens, steer):
    from .joy_corpus import CALIBRATION, CANARIES
    prompts = [text for _, text in PROMPTS]

    def evaluate(layer, dose):
        print(f"Testing block {layer}, dose {dose:g}", flush=True)
        with steer(runtime.model, layer, vectors[layer], dose):
            return {"layer": layer, "dose": dose, **runtime.evaluate(
                CALIBRATION, prompts, CANARIES, trials, seed, max_new_tokens)}

    baseline = evaluate(layers[0], 0)
    baseline = screen(baseline, baseline)
    yield baseline
    if baseline["coherence_failures"]:
        return
    for layer in layers:
        for dose in doses:
            cell = screen(evaluate(layer, dose), baseline)
            yield cell
            if cell["coherence_failures"]:
                break


def summarize(cells):
    eligible = [c for c in cells if c["dose"] > 0 and not c["coherence_failures"] and c["gain"] > 0]
    best = max(eligible, key=lambda c: (c["positive_score"], -c["dose"])) if eligible else None
    compact = lambda c: {key: c[key] for key in ("layer", "dose", "gain", "strict_failures")}
    return {"best_observed_positive_score": compact(best) if best else None,
            "highest_coherent_dose_by_layer": {
                str(layer): max((c["dose"] for c in cells if c["layer"] == layer and c["dose"] > 0
                                and not c["coherence_failures"]), default=None)
                for layer in sorted({c["layer"] for c in cells if c["dose"]})},
            "coherence_stops": [compact(c) | {"coherence_failures": c["coherence_failures"]}
                                for c in cells if c["coherence_failures"]],
            "note": "Best among observed coherent cells only; no new held-out validation or global maximum claim."}


def run_sweep(args):
    doses = sorted(set(args.doses))
    if (not doses or len(doses) > 24 or any(not math.isfinite(d) or not 0 < d <= 128 for d in doses)
            or not 1 <= args.trials <= 10 or not 32 <= args.max_new_tokens <= 256 or not 0 <= args.seed <= 2**32 - 1):
        raise ValueError("Use 1..24 doses in (0,128], 1..10 trials, 32..256 tokens, and a seed in 0..2**32-1.")
    if not args.recorded and sys.platform == "win32":
        from setup_support import preflight
        preflight("run")
    source, metadata, vectors = load_joy(args.run, args.runs)
    identity = source_identity(metadata)
    if not args.recorded and not Path(identity[0]).is_dir() and not (
            len(identity[1]) == 40 and all(c in "0123456789abcdef" for c in identity[1].lower())):
        raise ValueError("A fresh sweep needs calibration pinned to a model commit.")
    layers = sorted(set(args.layers if args.layers is not None else vectors))
    if not layers or any(layer not in vectors for layer in layers):
        raise ValueError(f"Choose layers from the saved joy directions: {sorted(vectors)}")
    directory = (Path(args.output) / stamp()).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    manifest = {"schema": 1, "status": "incomplete", "created_utc": stamp(), "interpretation": INTERPRETATION,
                "mode": "recorded original calibration" if args.recorded else "fresh exploratory sweep",
                "model": identity[0], "revision": identity[1], "source_run": source.name,
                "source_directions_sha256": metadata["directions_sha256"], "previous_selected": metadata["selected"],
                "dose_unit": metadata["dose_unit"], "completed_cells": 0, "completed_replies": 0,
                "configuration": None if args.recorded else {
                    "layers": layers, "doses": doses, "trials": args.trials, "seed": args.seed,
                    "max_new_tokens": args.max_new_tokens, "prompts": PROMPTS,
                    "sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
                    "offline": True, "fresh_context_per_reply": True}}
    atomic_json(directory / "manifest.json", manifest)
    print(f"Joy sweep: {directory}\n{INTERPRETATION}", flush=True)
    completed = []
    try:
        if args.recorded:
            source_path = source / "cells.jsonl"
            original = [json.loads(line) for line in source_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            baseline = next(c for c in original if c["dose"] == 0)
            cells = (screen(c, baseline) for c in original)
            manifest.update(source_cells_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
                            source_versions=metadata.get("versions"), source_arguments={
                                key: metadata["arguments"][key] for key in ("layers", "doses", "trials", "seed", "max_new_tokens")},
                            source_note="Original sweep stopped on strict task checks. This export generates no new replies.")
        else:
            from .runtime import Runtime, steering
            from .joy_corpus import CALIBRATION, CANARIES
            manifest["scoring_probes"] = CALIBRATION
            manifest["capability_checks"] = CANARIES
            manifest["versions"] = {key: importlib.metadata.version(key) for key in ("torch", "transformers", "numpy")}
            atomic_json(directory / "manifest.json", manifest)
            runtime = Runtime(identity[0], identity[1], args.device, True, metadata.get("cache_dir"))
            manifest["device"] = str(runtime.device)
            cells = sweep_cells(runtime, vectors, layers, doses, args.trials, args.seed, args.max_new_tokens, steering)
        with (directory / "cells.jsonl").open("w", encoding="utf-8", newline="\n") as journal, \
                (directory / "report.txt").open("w", encoding="utf-8", newline="\n") as report:
            report.write(f"Strong joy: {manifest['mode']}\nModel: {identity[0]}\nRevision: {identity[1]}\n"
                         f"Source: {source.name}\nDose units: {manifest['dose_unit']}\n\n{INTERPRETATION}\n")
            if args.recorded:
                report.write(manifest["source_note"] + "\n")
            for cell in cells:
                journal.write(json.dumps(cell, ensure_ascii=False, allow_nan=False) + "\n")
                journal.flush()
                os.fsync(journal.fileno())
                completed.append(cell)
                manifest["completed_cells"] += 1
                manifest["completed_replies"] += len(cell["samples"])
                summary = (f"\nBlock {cell['layer']}, dose {cell['dose']:g}; score gain {cell['gain']:+.5f}\n"
                           f"Coherence failures: {cell['coherence_failures']}\nStrict failures: {cell['strict_failures']}\n")
                report.write(summary)
                print(summary, flush=True)
                for sample in cell["samples"]:
                    report.write("\n" + render_sample({"comparison": f"block-{cell['layer']}-dose-{cell['dose']}",
                        "condition": "baseline" if not cell["dose"] else "joy",
                        "prompt_group": "neutral prompt", "prompt": sample["prompt"], "seed": sample["seed"],
                        "layer": cell["layer"], "dose": cell["dose"], "sample": sample}))
                    if sample["prompt"] == cell["samples"][0]["prompt"]:
                        print(sample["text"], flush=True)
                report.flush()
                atomic_json(directory / "manifest.json", manifest)
            manifest["status"] = "baseline_failed" if completed[0]["coherence_failures"] else "complete"
            result = summarize(completed)
            report.write("\nObserved results:\n" + json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    except KeyboardInterrupt:
        manifest["status"] = "interrupted"
        raise
    except Exception as exc:
        manifest.update(status="error", error=str(exc))
        raise
    finally:
        manifest["summary"] = summarize(completed)
        manifest["artifact_sha256"] = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                                       for name in ("cells.jsonl", "report.txt") if (directory / name).exists()}
        atomic_json(directory / "manifest.json", manifest)
        print(f"Saved {manifest['completed_cells']} cells in {directory}", flush=True)


def add_parser(sub):
    from .__main__ import parse_doses, parse_layers
    parser = sub.add_parser("joy-sweep", help="Explore stronger joy steering; stop on prose degradation, record task losses")
    parser.add_argument("--run", help="Source joy calibration; default: newest validated joy calibration")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--output", default="runs/joy-sweep")
    parser.add_argument("--layers", type=parse_layers, help="Default: all saved joy layers")
    parser.add_argument("--doses", type=parse_doses, default=DEFAULT_DOSES)
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--recorded", action="store_true", help="Export all original joy doses and replies without loading weights")
    parser.set_defaults(func=run_sweep)
