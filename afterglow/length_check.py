"""Additional descriptive checks of the length alternative, using only the archived scores."""

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean as avg

P = Path(__file__).resolve().parent
D = P / "data"


def read(name):
    return [
        json.loads(s)
        for s in (D / (name + ".jsonl")).read_text(encoding="utf8").splitlines()
    ]


def get():
    ratings = {}
    for row in read("fresh_ratings"):
        y = row["order"]
        key = (
            row["id"],
            row["note_order"],
            row["target"],
            row["condition"],
            row["task"],
            y,
        )
        assert key not in ratings
        ratings[key] = 1 / (
            1 + math.exp((row["logit_b"] - row["logit_a"]) * (1 - 2 * y))
        )
    assert len(ratings) == 1920
    F = {}
    for row in read("fresh"):
        key = (row["id"], row["order"], row["target"], row["condition"])
        assert key not in F
        assert row["people"][row["target"]] == row["writer"]
        assert row["slot"] == row["target"] ^ row["order"]
        row["masked"] = avg(ratings[key + ("masked", y)] for y in (0, 1))
        row["joy"] = avg(ratings[key + ("joy", y)] for y in (0, 1))
        row["ab"] = ratings[key + ("masked", 0)]
        row["ba"] = ratings[key + ("masked", 1)]
        F[key] = row
    assert len(F) == 480
    out = []
    for (s, o, t, c), a in F.items():
        if c != "strong":
            continue
        b = F[s, o, t, "strong_other"]
        assert (
            a["prompt"] == b["prompt"]
            and a["stream"] == b["stream"]
            and a["writer"] == b["writer"]
        )
        d = {k: a[k] - b[k] for k in ("words", "tokens", "masked", "joy", "ab", "ba")}
        d.update(scene=s, order=o, slot=a["slot"], target=t, writer=a["writer"])
        out.append(d)
    assert len(out) == 96
    return out


def by_scene(records, field):
    x = defaultdict(list)
    for r in records:
        x[r["scene"]].append(r[field])
    return [avg(v) for v in x.values()]


def report(name, records):
    if not records:
        print(name, "no pairs")
        return
    d = by_scene(records, "masked")
    print(
        f"{name:16}  {len(records):2d}  {len(d):2d}  {sum(t > 0 for t in d):2d}   "
        + "   ".join(
            f"{avg(by_scene(records, k)):+.4f}"
            for k in ("masked", "joy", "ab", "ba", "words", "tokens")
        )
    )


def main():
    records = get()
    print(
        "criterion        pairs n  pos   masked   original    yes A     yes B    words    tokens"
    )
    report("all", records)
    for k in ["words", "tokens"]:
        for b in (0, 1, 2, 3, 5):
            report(f"abs({k}) <= {b}", [r for r in records if abs(r[k]) <= b])
        report(k + " shorter", [r for r in records if r[k] < 0])
        report(k + " longer", [r for r in records if r[k] > 0])
    for k in ("order", "target", "slot"):
        for t in [0, 1]:
            report(f"{k} {t}", [r for r in records if r[k] == t])
    report(
        "both within 2",
        [r for r in records if max(abs(r[k]) for k in ("words", "tokens")) <= 2],
    )
    report(
        "both shorter",
        [r for r in records if max(r[k] for k in ("words", "tokens")) < 0],
    )


if __name__ == "__main__":
    main()
