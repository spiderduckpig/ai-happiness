"""Independent extraction of crossed-source log odds and background contrasts."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

D = Path(__file__).resolve().parent / "data"


def read(model):
    scores = defaultdict(dict)
    for line in (D / (model + "_pulse.jsonl")).read_text("utf8").splitlines():
        x = json.loads(line)
        k = x["k"]
        a = x["access"]
        if not (
            k
            and x["v"] == -k
            and a
            in ("000", "001", "010", "011", "100", "101", "110", "111", "pre0", "pre1")
        ):
            continue
        z = scores[x["index"], x["task"], a]
        i = (k, x["order"], x["cue"])
        assert i not in z
        z[i] = (x["logit_a"] - x["logit_b"]) * k * (-1) ** sum(i[1:])
    assert len(scores) == 16 * 2 * 10 and all(len(z) == 8 for z in scores.values())
    vals = {u: fmean(d.values()) for u, d in scores.items()}
    with (D / "lookup_scenes.csv").open(encoding="utf8", newline="") as f:
        expected = {
            (int(r["index"]), r["task"], r["experiment"]): float(r["effect"])
            for r in csv.DictReader(f)
            if r["model"] == model and r["stage"] == "pulse" and r["mode"] == "C"
        }
    assert max(abs(v - expected[k]) for k, v in vals.items()) < 1e-9
    for t in ("who", "what"):
        for j in range(16):
            x = {a: v for (i, s, a), v in vals.items() if (i, s) == (j, t)}
            assert x["000"] == 0
            yield {
                "model": model,
                "task": t,
                "index": j,
                "isolated": x["010"] - x["100"],
                "background": x["011"] - x["101"],
                "delta": (x["011"] - x["101"]) - (x["010"] - x["100"]),
                "state": x["010"],
                "name": x["100"],
                "other": x["001"],
                "state_add": x["011"] - x["001"],
                "name_add": x["101"] - x["001"],
                "last_state": x["111"] - x["101"],
                "last_name": x["111"] - x["011"],
                "interaction": x["110"] - x["010"] - x["100"] + x["000"],
                "combined": x["111"],
            }


def main():
    for m in ["q4", "q06", "olmo"]:
        data = list(read(m))
        for task in ["who", "what"]:
            a = [d for d in data if d["task"] == task]
            print(m, task, "(mean, # above zero)")
            for k in list(a[0])[3:]:
                z = [v[k] for v in a]
                print(f"{k} {fmean(z):+.4f} {sum(x > 0 for x in z)}", end=" | ")
            print()


def audit_values():
    # The advantage for state access minus name access, on three scales.
    with (D / "lookup_scenes.csv").open(encoding="utf8", newline="") as f:
        scored = {
            (r["model"], r["task"], int(r["index"]), r["experiment"]): r
            for r in csv.DictReader(f)
            if r["stage"] == "pulse" and r["mode"] == "C"
        }
    for model in ("q4", "q06", "olmo"):
        scenes = list(read(model))
        for task in ("who", "what"):
            samples = [x for x in scenes if x["task"] == task]
            floor = min(min(x["isolated"], x["background"]) for x in samples)
            shapley = fmean((x["isolated"] + x["background"]) / 2 for x in samples)
            print(
                model,
                task,
                "lower envelope",
                format(floor, ".6f"),
                "Shapley difference",
                format(shapley, ".6f"),
            )
            assert all(x["state_add"] > 0 > x["name_add"] for x in samples)
            for scale in ("effect", "probability", "binary"):
                differences = []
                for i in range(16):
                    for other in ("0", "1"):
                        a = scored[model, task, i, "01" + other]
                        b = scored[model, task, i, "10" + other]
                        differences.append(float(a[scale]) - float(b[scale]))
                print(
                    scale,
                    "win/tie/loss",
                    sum(d > 0 for d in differences),
                    sum(d == 0 for d in differences),
                    sum(d < 0 for d in differences),
                )


if __name__ == "__main__":
    main()
    audit_values()
