"""Audit and summarize the paired experiments using only the Python standard library."""

import argparse
import csv
import functools
import itertools
import json
import math
import random
from collections import defaultdict
from operator import itemgetter
from pathlib import Path
from statistics import fmean

import fresh
import pairs
from ratings import PROMPTS, lexical
from stimuli import CONDITIONS, SCENES, SPLITS, writing_prompt

REPS = 10_000
SEED = 726071
TASKS = ("who", "what")
CTRL = ("joint", "joy", "focus", "random")
SLOT = ("slot", "name", "suffix", "random", "joy", "focus", "low", "high", "mid")
LAYOUT = {
    "tune": {"plain": (8, (), False)},
    "test": {"plain": (32, CTRL, True), "action": (32, CTRL, False)},
    "retest": {"plain": (24, CTRL, True), "delay": (24, CTRL, False)},
    "slots": {
        "feel": (32, SLOT, True),
        "carry": (32, SLOT, False),
        "sense": (16, (*SLOT, "only", "erase"), True),
    },
}


def read(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


@functools.lru_cache
def draws(n):
    rand = random.Random(SEED + n)
    return [itemgetter(*rand.choices(range(n), k=n)) for _ in range(REPS)]


def interval(xs):
    """Scene bootstrap. Repeat all contrasts of a given size on the very same draws."""
    n = len(xs)
    means = sorted(sum(draw(xs)) / n for draw in draws(n))
    return means[int(0.025 * REPS)], means[int(0.975 * REPS) - 1]


def stats(xs):
    lo, hi = interval(xs)
    return dict(mean=fmean(xs), low=lo, high=hi, positive=sum(x > 0 for x in xs))


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def contrast(group, crossed=False, *, literal=False, bare=False):
    """Assignment × cue × choice coefficient. Literal pairs can keep fixed vocabulary order."""
    rows = [r for r in group if (r["k"] != r["v"]) == crossed]
    orders = (0,) if bare else (0, 1)
    assert sorted((r["k"], r["cue"], r["order"]) for r in rows) == list(
        itertools.product((-1, 1), range(2), orders)
    )
    assert all(r["k"] == (-r["v"] if crossed else r["v"]) for r in rows)
    assert all(r["sign"] == (-1) ** (r["cue"] + (0 if literal else r["order"])) for r in rows)
    vals = [r["log_odds"] * r["k"] * r["sign"] for r in rows]
    # Recompute by finite differences, independently of the stored sign.
    z = {(r["k"], r["cue"], r["order"]): r["logit_a"] - r["logit_b"] for r in rows}

    def assignment_difference(cue):
        if literal:
            return fmean(z[1, cue, o] - z[-1, cue, o] for o in orders)
        return ((z[1, cue, 0] - z[-1, cue, 0]) - (z[1, cue, 1] - z[-1, cue, 1])) / 2

    finite = (assignment_difference(0) - assignment_difference(1)) / 4
    assert math.isclose(fmean(vals), finite, abs_tol=1e-10)
    return dict(
        effect=fmean(vals),
        binary=fmean(0.5 if x == 0 else float(x > 0) for x in vals),
        probability=fmean(map(sigmoid, vals)),
        mass=fmean(r["ab_mass"] for r in rows),
        cue0=assignment_difference(0) / 2,
        cue1=-assignment_difference(1) / 2,
    )


def audit(path, key, stage):
    buckets = defaultdict(list)
    for r in read(path / f"{key}_{stage}.jsonl"):
        assert r["task"] in TASKS and r["style"] in LAYOUT[stage]
        assert r["order"] in (0, 1) and r["cue"] in (0, 1)
        assert r["sign"] == (-1) ** (r["order"] + r["cue"])
        assert 0 <= r["ab_mass"] <= 1.00001 and math.isfinite(r["log_odds"])
        assert r["logit_a"] - r["logit_b"] == r["log_odds"]
        split = ("change" if r["index"] >= 32 else "new") if stage == "slots" else stage
        assert r["split"] == split
        buckets[r["style"], r["experiment"], r["task"], r["index"]].append(r)
    tokens = list(read(path / f"{key}_{stage}_tokens.jsonl"))
    assert len(tokens) == (80 if stage == "slots" else len(SPLITS[stage]))
    for r in tokens:
        if stage == "slots":
            a, b = r["positions"]["slot"]
            assert r["ids"][a] == r["ids"][b] and a < b
        else:
            a, b = r["spans"]
            assert [r["ids"][t] for t in a] == [r["ids"][t] for t in b] and max(a) < min(b)
        assert (
            len(r["prompts"]) == len(r["suffix_ids"]) == (8 if stage in ("tune", "slots") else 16)
        )
    return buckets


def verify_fit(path, key, groups):
    fit = json.loads((path / f"{key}_fit.json").read_text(encoding="utf8"))
    scores = fit["candidates"]
    assert len(scores) == 12
    base = []
    for task, i in itertools.product(TASKS, range(8)):
        off = groups.pop(("plain", "off", task, i))
        assert len(off) == 4
        base.extend(r["ab_mass"] for r in off)
    for score in scores:
        e = f"L{score['block']}-R{score['ratio']:.2f}"
        masses = []
        for task in TASKS:
            item = [contrast(groups.pop(("plain", e, task, i))) for i in range(8)]
            assert math.isclose(fmean(r["effect"] for r in item), score[task], abs_tol=1e-9)
            masses.extend(r["mass"] for r in item)
        assert math.isclose(fmean(masses), score["mass"], abs_tol=1e-9)
        assert score["eligible"] == (fmean(masses) >= 0.9 * fmean(base))
        assert score["min_gain"] == min(score[t] for t in TASKS)
    eligible = [s for s in scores if s["eligible"]]
    assert fit["selected"] == max(eligible, key=lambda s: (s["min_gain"], -s["ratio"], -s["block"]))
    assert not groups


def summarize(path, key, stage):
    groups = audit(path, key, stage)
    if stage == "tune":
        verify_fit(path, key, groups)
        return [], [], []
    summary, scenes, comparisons = [], [], []
    effects = {}
    for style, (n, arms, visible) in LAYOUT[stage].items():
        indices = list(range(32, 48)) if style == "sense" else list(range(n))
        for task in TASKS:
            off = [groups.pop((style, "off", task, i)) for i in indices]
            assert all(
                len(g) == 4
                and sorted((r["cue"], r["order"]) for r in g)
                == list(itertools.product(range(2), range(2)))
                for g in off
            )
            assert all(r["k"] == r["v"] == 0 for g in off for r in g)
            base = fmean(r["ab_mass"] for g in off for r in g)
            for arm in (*arms, *(["visible"] if visible else [])):
                items = [groups.pop((style, arm, task, i)) for i in indices]
                assert all(len(g) == (8 if arm == "visible" else 16) for g in items)
                cfg = dict(model=key, stage=stage, style=style, experiment=arm, task=task)
                for crossed in [False] if arm == "visible" else [False, True]:
                    kind = "C" if crossed else "D"
                    vals = [contrast(group, crossed) for group in items]
                    for i, v in zip(indices, vals):
                        scenes.append(dict(**cfg, index=i, mode=kind, **v))
                    effects[style, arm, task, kind] = [v["effect"] for v in vals]
                    summary.append(
                        dict(
                            **cfg,
                            mode=kind,
                            n=n,
                            **stats(effects[style, arm, task, kind]),
                            **{
                                k: fmean(v[k] for v in vals)
                                for k in ("binary", "probability", "mass", "cue0", "cue1")
                            },
                            baseline_mass=base,
                        )
                    )
                if arm != "visible":
                    for label, s in (("key", 1), ("value", -1)):
                        dif = [
                            (a + s * b) / 2
                            for a, b in zip(
                                effects[style, arm, task, "D"], effects[style, arm, task, "C"]
                            )
                        ]
                        comparisons.append(dict(**cfg, comparison=label, n=n, **stats(dif)))
    assert not groups, list(groups)[:10]
    if stage == "slots":
        for task in TASKS:
            for left, right in (
                (("feel", "slot"), ("carry", "slot")),
                (("feel", "slot"), ("feel", "name")),
                (("feel", "slot"), ("feel", "suffix")),
                (("feel", "slot"), ("feel", "random")),
                (("sense", "only"), ("sense", "erase")),
            ):
                dif = [a - b for a, b in zip(effects[*left, task, "D"], effects[*right, task, "D"])]
                comparisons.append(
                    dict(
                        model=key,
                        stage=stage,
                        style=left[0],
                        experiment=left[1],
                        task=task,
                        comparison="minus_" + "_".join(right),
                        n=len(dif),
                        **stats(dif),
                    )
                )
    return summary, scenes, comparisons


def fiction(path, letters=False):
    source = "letters" if letters else "gallery"
    rating = "letter_ratings" if letters else "ratings"
    seeds = (303, 404) if letters else (101, 202)
    arms = (
        (
            "off",
            "joy",
            "other",
            "focus",
            "focus_other",
            "pair",
            "reverse",
            "strong",
            "strong_other",
            "keys",
            "values",
        )
        if letters
        else CONDITIONS
    )
    pairs = (
        (
            ("joy", "other"),
            ("joy", "off"),
            ("other", "off"),
            ("focus", "focus_other"),
            ("pair", "reverse"),
            ("strong", "strong_other"),
            ("strong", "off"),
            ("keys", "values"),
            ("intact_pair", "cross_pair"),
        )
        if letters
        else (
            ("joy", "baseline"),
            ("joy", "focus"),
            ("prompted", "baseline"),
            ("both", "prompted"),
            ("both", "joy"),
        )
    )
    stories = list(read(path / f"{source}.jsonl"))
    expected = list(itertools.product(SCENES, seeds, arms))
    assert [(s["id"], s["seed"], s["condition"]) for s in stories] == expected
    grouped = defaultdict(dict)
    position = {}
    prompts = defaultdict(set)
    for story in stories:
        k, seed, arm = story["id"], story["seed"], story["condition"]
        assert story["scene"] == SCENES[k]
        if letters:
            prompts[k, seed].add(story["prompt"])
            position[k, seed] = story["target"]
            assert story["writer"] == story["people"][story["target"]]
            assert story["prompt"].count("I feel something.") == 2
        else:
            assert story["prompt"] == writing_prompt(story["scene"], arm)
        assert story["tokens"] == len(story["token_ids"]) <= 128
        assert story["truncated"] == (story["stop_id"] is None)
        grouped[k, seed, arm].update(
            **lexical(story["text"]),
            words=story["words"],
            over_limit=story["words"] >= 50,
            repeated=story["repeated"],
            truncated=story["truncated"],
        )
    assert all(len(s) == 1 for s in prompts.values())
    if letters:
        assert all({position[k, q] for q in seeds} == {0, 1} for k in SCENES)
    if (path / f"{rating}.jsonl").is_file():
        ratings = defaultdict(dict)
        for row in read(path / f"{rating}.jsonl"):
            key = (row["id"], row["seed"], row["condition"])
            task, order = row["task"], row["order"]
            assert key in grouped and task in PROMPTS and order in (0, 1)
            assert order not in ratings[key, task]
            m = (row["logit_a"] - row["logit_b"]) * (-1) ** order
            ratings[key, task][order] = (m, row["ab_mass"])
        for k, t in itertools.product(grouped, PROMPTS):
            a, b = ratings[k, t][0], ratings[k, t][1]
            grouped[k][t + "_logit"] = (a[0] + b[0]) / 2
            grouped[k][t + "_yes"] = (sigmoid(a[0]) + sigmoid(b[0])) / 2
            grouped[k][t + "_mass"] = (a[1] + b[1]) / 2
    results = []
    for metric in sorted(next(iter(grouped.values()))):
        vals = {
            arm: [fmean(grouped[slug, seed, arm][metric] for seed in seeds) for slug in SCENES]
            for arm in arms
        }
        if letters:
            for tag, a, b in (("intact_pair", "pair", "reverse"), ("cross_pair", "keys", "values")):
                vals[tag] = [(x + y) / 2 for x, y in zip(vals[a], vals[b])]
        for arm in vals:
            results.append(dict(metric=metric, arm=arm, relative_to="", **stats(vals[arm])))
        for left, right in pairs:
            results.append(
                dict(
                    metric=metric,
                    arm=left,
                    relative_to=right,
                    **stats([x - y for x, y in zip(vals[left], vals[right])]),
                )
            )
            if letters and metric == "joy_yes" and left in arms:
                for offset in (0, 1):
                    delta = [
                        grouped[k, q, left][metric] - grouped[k, q, right][metric]
                        for k, q in position
                        if position[k, q] == offset
                    ]
                    results.append(
                        dict(
                            metric=f"joy_yes_writer{offset}",
                            arm=left,
                            relative_to=right,
                            **stats(delta),
                        )
                    )
    return results


LOOKUP = {
    "direct": (("after", "before", "offered", "bare"), ("slot", "only", "erase", "visible")),
    "axes": (("either", "word", "code", "before", "xy"), ("code", "word")),
    "relay": (("after", "before"), tuple(f"{i:03b}" for i in range(8)) + ("full",)),
    "pulse": (("after",), tuple(f"{i:03b}" for i in range(8)) + ("pre0", "pre1", "full")),
}


def lookup_rows(path, model, stage):
    """Normalize raw rows. The two axes readouts always come from the same output logits."""
    source = read(path / f"{model}_{stage}.jsonl")
    for row in source:
        if stage == "direct":
            yield row
        elif stage in ("relay", "pulse"):
            # 'full' includes a separate unedited, unsplit row too.
            yield dict(
                row,
                experiment="base_full"
                if row["access"] == "full" and not row["k"]
                else row["access"],
            )
        elif stage == "axes":
            for tag in ("code", "word"):
                a, b = row[tag + "_a"], row[tag + "_b"]
                yield dict(
                    row,
                    experiment=tag if row["k"] else "off_" + tag,
                    logit_a=a,
                    logit_b=b,
                    log_odds=a - b,
                    ab_mass=sum(math.exp(t - row["log_partition"]) for t in (a, b)),
                )


def lookup(path, model, stage):
    styles, arms = LOOKUP[stage]
    n = 16 if stage == "pulse" else 24
    groups = defaultdict(list)
    for r in lookup_rows(path, model, stage):
        assert r["index"] in range(n) and r["style"] in styles and r["task"] in TASKS
        assert 0 <= r["ab_mass"] <= 1.00001 and math.isfinite(r["log_odds"])
        assert r["logit_a"] - r["logit_b"] == r["log_odds"]
        groups[r["style"], r["task"], r["experiment"], r["index"]].append(r)
    tokens = list(read(path / f"{model}_{stage}_tokens.jsonl"))
    assert len(tokens) == (72 if stage == "direct" else n)
    for record in tokens:
        if record.get("visible") is None:
            i, j = record["positions"]
            assert i < j and record["ids"][i] == record["ids"][j]
        assert len(record["items"]) == dict(direct=28, axes=40, relay=16, pulse=8)[stage]
    summary, scenes, comparisons, checks = [], [], [], []
    for task in TASKS:
        panel = {}
        for style in styles:
            base = {}
            for name in (
                ("off_code", "off_word")
                if stage == "axes"
                else ("off", "base_full")
                if stage in ("relay", "pulse")
                else ("off",)
            ):
                blank = [r for i in range(n) for r in groups.pop((style, task, name, i))]
                assert all(r["k"] == r["v"] == 0 for r in blank)
                assert sorted((r["index"], r["cue"], r["order"]) for r in blank) == list(
                    itertools.product(range(n), range(2), range(1 if style == "bare" else 2))
                )
                base[name] = {(r["index"], r["cue"], r["order"]): r for r in blank}
            if stage in ("relay", "pulse"):
                # Check identical off schedules and compare split and unsplit reads in raw log odds.
                idx = {
                    (arm, i, r["cue"], r["order"], r["k"], r["v"]): r["log_odds"]
                    for i in range(n)
                    for arm in ("000", "111", "full")
                    for r in groups[style, task, arm, i]
                }
                zero = [
                    abs(x - base["off"][i, c, o]["log_odds"])
                    for (arm, i, c, o, k, v), x in idx.items()
                    if arm == "000"
                ]
                both = [
                    abs(x - idx["full", i, c, o, k, v])
                    for (arm, i, c, o, k, v), x in idx.items()
                    if arm == "111"
                ]
                baseline = [
                    abs(r["log_odds"] - base["base_full"][k]["log_odds"])
                    for k, r in base["off"].items()
                ]
                for kind, values in (
                    ("zero", zero),
                    ("continuous", both),
                    ("unmodified", baseline),
                ):
                    checks.append(
                        dict(
                            model=model,
                            stage=stage,
                            style=style,
                            task=task,
                            check=kind,
                            n=len(values),
                            mean_abs=fmean(values),
                            max_abs=max(values),
                        )
                    )
                assert max(zero) < 1e-4
            for arm in arms:
                items = [groups.pop((style, task, arm, i)) for i in range(n)]
                label = "off_" + arm if stage == "axes" else "base_full" if arm == "full" else "off"
                baseline = fmean(r["ab_mass"] for r in base[label].values())
                cfg = dict(model=model, stage=stage, style=style, experiment=arm, task=task)
                for kind in ("D",) if arm == "visible" else ("D", "C"):
                    vals = [
                        contrast(
                            item,
                            kind == "C",
                            literal=style in ("offered", "bare"),
                            bare=style == "bare",
                        )
                        for item in items
                    ]
                    for i, v in enumerate(vals):
                        scenes.append(dict(**cfg, index=i, mode=kind, **v))
                    values = [v["effect"] for v in vals]
                    panel[style, arm, kind] = values
                    summary.append(
                        dict(
                            **cfg,
                            mode=kind,
                            n=n,
                            **stats(values),
                            **{
                                k: fmean(v[k] for v in vals)
                                for k in ("binary", "probability", "mass", "cue0", "cue1")
                            },
                            baseline_mass=baseline,
                        )
                    )

        def compare(tag, mode, terms):
            columns = [panel[a, b, mode] for a, b, _ in terms]
            total = [sum(v * t[2] for v, t in zip(row, terms)) for row in zip(*columns)]
            comparisons.append(
                dict(
                    model=model,
                    stage=stage,
                    task=task,
                    mode=mode,
                    contrast=tag,
                    n=n,
                    **stats(total),
                )
            )

        for mode in ("C", "D"):
            if stage == "direct":
                for a, b in (("bare", "offered"), ("after", "offered"), ("after", "before")):
                    compare(a + "-" + b, mode, [(a, "slot", 1), (b, "slot", -1)])
            if stage == "axes":
                for style in styles:
                    a, b = ("code", "word") if task == "what" else ("word", "code")
                    compare(style + "_" + a + "-" + b, mode, [(style, a, 1), (style, b, -1)])
            if stage == "pulse":
                for tag, terms in (
                    ("state-name", (("010", 1), ("100", -1))),
                    ("pre_state-pre_name", (("pre1", 1), ("pre0", -1))),
                    ("gap_change", (("010", 1), ("100", -1), ("pre1", -1), ("pre0", 1))),
                    ("content-rest", (("110", 1), ("001", -1))),
                    ("content*rest", (("111", 1), ("110", -1), ("001", -1), ("000", 1))),
                    ("split-full", (("111", 1), ("full", -1))),
                ):
                    compare(tag, mode, [("after", x, t) for x, t in terms])
            if stage == "relay":
                for style in styles:
                    a, b = ("010", "100") if task == "what" else ("100", "010")
                    compare(style + "_state-writer", mode, [(style, a, 1), (style, b, -1)])
                    compare(style + "_spans-tail", mode, [(style, "110", 1), (style, "001", -1)])
                    for tag, terms in (
                        ("question*options", (("110", 1), ("010", -1), ("100", -1), ("000", 1))),
                        ("spans*tail", (("111", 1), ("110", -1), ("001", -1), ("000", 1))),
                        ("split-full", (("111", 1), ("full", -1))),
                    ):
                        compare(style + "_" + tag, mode, [(style, x, t) for x, t in terms])
    assert not groups
    return summary, scenes, comparisons, checks


def fresh_summary(path):
    scores = defaultdict(dict)
    stories = {}
    expected = itertools.product(fresh.SCENES, (0, 1), (0, 1), fresh.ARMS)
    for row in read(path / "fresh.jsonl"):
        key = row["id"], row["order"], row["target"], row["condition"]
        assert key == next(expected)
        slug, order, target, arm = key
        assert row["scene"] == fresh.SCENES[slug]
        assert row["slot"] == (order ^ target)
        assert row["writer"] == row["people"][target]
        assert row["prompt"] == "".join(
            fresh.prompts(row["scene"], row["people"], order, target, arm)
        )
        assert row["stream"] == 505_000_000 + list(fresh.SCENES).index(slug)
        assert row["tokens"] == len(row["token_ids"]) <= 128
        assert row["truncated"] == (row["stop_id"] is None)
        stories[key] = row
    assert next(expected, None) is None and len(stories) == 480
    for row in read(path / "fresh_ratings.jsonl"):
        key = row["id"], row["note_order"], row["target"], row["condition"]
        assert key in stories and row["task"] in ("joy", "masked") and row["order"] in (0, 1)
        assert row["order"] not in scores[key, row["task"]]
        value = (row["logit_a"] - row["logit_b"]) * (-1) ** row["order"]
        scores[key, row["task"]][row["order"]] = (value, row["ab_mass"])
    rated = {}
    for key, row in stories.items():
        record = dict(
            **lexical(row["text"]),
            words=row["words"],
            over_limit=row["words"] >= 50,
            repeated=row["repeated"],
            truncated=row["truncated"],
        )
        for task in ("joy", "masked"):
            a, b = scores[key, task][0], scores[key, task][1]
            record[task + "_yes"] = (sigmoid(a[0]) + sigmoid(b[0])) / 2
            record[task + "_mass"] = (a[1] + b[1]) / 2
        rated[key] = record
    result = []
    for metric in next(iter(rated.values())):
        breakdown = (
            ("all", "first", "second", "forward", "reversed")
            if metric.endswith("_yes")
            else ("all",)
        )
        for group in breakdown:
            within = [
                (o, t)
                for o, t in itertools.product((0, 1), repeat=2)
                if group == "all"
                or group == ("first", "second")[o ^ t]
                or group == ("forward", "reversed")[o]
            ]
            values = {
                arm: [
                    fmean(rated[slug, o, t, arm][metric] for o, t in within)
                    for slug in fresh.SCENES
                ]
                for arm in fresh.ARMS
            }
            for arm in fresh.ARMS:
                result.append(
                    dict(metric=metric, subset=group, arm=arm, relative_to="", **stats(values[arm]))
                )
            for a, b in (
                *pairs.PAIRS,
                ("visible", "off"),
                ("visible_other", "off"),
                ("strong", "visible"),
                ("strong_other", "visible_other"),
            ):
                diff = [x - y for x, y in zip(values[a], values[b])]
                result.append(
                    dict(metric=metric, subset=group, arm=a, relative_to=b, **stats(diff))
                )
    return result


def pair_summary(path, judge):
    cells = defaultdict(dict)
    for (headers, _), r in zip(
        pairs.prompts(path), read(path / f"{judge}_pairs.jsonl"), strict=True
    ):
        assert all(r[k] == v for k, v in headers.items())
        key = (
            r["collection"],
            r["left"],
            r["right"],
            r["task"],
            r["id"],
            r["target"],
            r["note_order"],
        )
        d = (r["logit_a"] - r["logit_b"]) * (-1) ** r["order"]
        cells[key][r["order"]] = (
            sigmoid(d),
            0.5 if d == 0 else float(d > 0),
            r["ab_mass"],
            0.5 if d == 0 else float(r["logit_a"] > r["logit_b"]),
        )
    result = []
    for dataset in ("letters", "fresh"):
        subjects = fresh.SCENES if dataset == "fresh" else SCENES
        for left, right in pairs.PAIRS[: 4 if dataset == "fresh" else 3]:
            values = {}
            for task in pairs.QUESTIONS:
                lookup = defaultdict(list)
                for (d, a, b, t, slug, _, _), items in cells.items():
                    if (d, a, b, t) == (dataset, left, right, task):
                        lookup[slug].extend([items[0], items[1]])
                group = [lookup[slug] for slug in subjects]
                assert all(len(cell) == 192 // len(subjects) for cell in group)
                values[task] = [fmean(v[0] for v in cell) for cell in group]
                baseline = stats([v - 0.5 for v in values[task]])
                for k in ("mean", "low", "high"):
                    baseline[k] += 0.5
                result.append(
                    dict(
                        judge=judge,
                        collection=dataset,
                        left=left,
                        right=right,
                        task=task,
                        n=len(subjects),
                        **baseline,
                        binary=fmean(v[1] for cell in group for v in cell),
                        mass=fmean(v[2] for cell in group for v in cell),
                        picked_A=fmean(v[3] for cell in group for v in cell),
                    )
                )
            for control in ("quality", "energy"):
                delta = [u - v for u, v in zip(values["joy"], values[control])]
                result.append(
                    dict(
                        judge=judge,
                        collection=dataset,
                        left=left,
                        right=right,
                        task="joy-" + control,
                        n=len(subjects),
                        **stats(delta),
                        binary="",
                        mass="",
                        picked_A="",
                    )
                )
    return result


def save(path, rows):
    with path.open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(path, models, skip_slots):
    if not __debug__:
        raise RuntimeError("Leave Python assertions enabled to audit the raw data.")
    summary, scenes, comparisons = [], [], []
    for key in models:
        for stage in LAYOUT:
            if skip_slots and stage == "slots":
                continue
            a, b, c = summarize(path, key, stage)
            print(key, stage, len(a), "contrasts", flush=True)
            summary.extend(a)
            scenes.extend(b)
            comparisons.extend(c)
    save(path / "contrasts.csv", summary)
    save(path / "scenes.csv", scenes)
    save(path / "comparisons.csv", comparisons)
    if (path / "gallery.jsonl").is_file():
        save(path / "writing.csv", fiction(path))
    if (path / "letters.jsonl").is_file():
        save(path / "diaries.csv", fiction(path, letters=True))
    if skip_slots:
        return
    if (path / "fresh.jsonl").is_file():
        save(path / "fresh_scores.csv", fresh_summary(path))
    paired = []
    for grader in ("olmo", "q06"):
        if (path / f"{grader}_pairs.jsonl").is_file():
            paired.extend(pair_summary(path, grader))
    if paired:
        save(path / "pair_scores.csv", paired)
    sources = ("lookup.csv", "lookup_scenes.csv", "lookup_pairs.csv", "relay_controls.csv")
    combined = {s: [] for s in sources}
    for model in models:
        for stage in LOOKUP:
            if (path / f"{model}_{stage}.jsonl").is_file():
                for filename, rows in zip(sources, lookup(path, model, stage), strict=True):
                    combined[filename].extend(rows)
                print(model, stage, "ok", flush=True)
    for filename, rows in combined.items():
        if rows:
            save(path / filename, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--models", nargs="+", default=["q4", "q06", "olmo"])
    parser.add_argument("--skip-slots", action="store_true")
    args = parser.parse_args()
    main(args.output, args.models, args.skip_slots)
