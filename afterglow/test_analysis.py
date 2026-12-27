"""CPU regression checks for assignment coding, token layouts and paired narratives."""

import ast
import csv
import itertools
import json
import re
import unittest
from pathlib import Path

from analyze import contrast, read
from fresh import redact
from ratings import lexical
from replay import commands

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def nuisance(k, u, o):
    """Arbitrary biases through order two should cancel in a three-factor contrast."""
    return 5 + 3 * k + 8 * u - 2 * o + 11 * k * u - 7 * k * o + 13 * u * o


def synthetic(intact, conflict):
    for k, v, cue, order in itertools.product((-1, 1), (-1, 1), (0, 1), (0, 1)):
        u, o = (-1) ** cue, (-1) ** order
        signal = intact if k == v else conflict
        y = nuisance(k, u, o) + k * u * o * signal
        yield dict(
            k=k,
            v=v,
            cue=cue,
            order=order,
            sign=u * o,
            logit_a=y / 2,
            logit_b=-y / 2,
            log_odds=y,
            ab_mass=0.9,
        )


class Factorial(unittest.TestCase):
    def test_sign_and_scale(self):
        group = list(synthetic(2.75, -1.25))
        d, c = contrast(group), contrast(group, True)
        self.assertEqual(d["effect"], 2.75)
        self.assertEqual(c["effect"], -1.25)
        self.assertEqual(d["effect"], (d["cue0"] + d["cue1"]) / 2)

    def test_lower_terms_cancel(self):
        group = list(synthetic(0, 0))
        self.assertEqual(contrast(group)["effect"], 0)
        self.assertEqual(contrast(group, True)["effect"], 0)

    def test_incomplete_or_mislabeled(self):
        group = list(synthetic(3, -2))
        with self.assertRaises(AssertionError):
            contrast(group[1:])
        with self.assertRaises(AssertionError):
            contrast(group + [group[0]])
        group[0]["sign"] *= -1
        with self.assertRaises(AssertionError):
            contrast(group)

    def test_literal_candidates(self):
        group = list(synthetic(0, 0))
        for r in group:
            sign = (-1) ** r["cue"]
            y = 0.75 * r["k"] * sign + 6 * r["k"] + sign + 5 * r["order"]
            r.update(sign=sign, logit_a=y, logit_b=0, log_odds=y)
        self.assertEqual(contrast(group, literal=True)["effect"], 0.75)
        self.assertEqual(
            contrast([r for r in group if r["order"] == 0], literal=True, bare=True)["effect"], 0.75
        )

    def test_mask(self):
        sample = "Joyce, JOY! A smile. Enjoined."
        self.assertTrue(all(lexical(sample).values()))
        self.assertEqual(redact(sample), "Joyce, [word]! A [word]. Enjoined.")
        self.assertFalse(any(lexical(redact(sample)).values()))


class Archive(unittest.TestCase):
    def test_model_replay_entries(self):
        for cmd in commands(Path("replication")):
            self.assertEqual(cmd[0:3], ["uv", "run", "--frozen"])
            script = next(x for x in cmd if x.endswith(".py"))
            ast.parse((ROOT / script).read_text(encoding="utf8"))

    def test_name_pools(self):
        seen = set()
        for filename, name, n in (
            ("stimuli.py", "NAMES", 128),
            ("slots.py", "PEOPLE", 96),
            ("direct.py", "NAMES", 48),
            ("axes.py", "NAMES", 48),
        ):
            tree = ast.parse((ROOT / filename).read_text(encoding="utf8"))
            expr = next(
                s.value
                for s in tree.body
                if isinstance(s, ast.Assign)
                and isinstance(s.targets[0], ast.Name)
                and s.targets[0].id == name
            )
            pool = set(ast.literal_eval(expr.func.value).split())
            self.assertEqual(len(pool), n)
            self.assertFalse(pool & seen)
            seen |= pool

    def test_unchanged_prompt_and_stream(self):
        for filename, expected in (("letters", 1056), ("gallery", 480), ("fresh", 480)):
            stories = list(read(DATA / f"{filename}.jsonl"))
            self.assertEqual(len(stories), expected)
            prompts = {}
            for s in stories:
                if s["condition"].startswith("visible") or s["condition"] in ("both", "prompted"):
                    continue
                key = (s["id"], s.get("seed"), s.get("target"), s.get("order"))
                prompts.setdefault(key, (s["prompt"], s["stream"]))
                self.assertEqual(prompts[key], (s["prompt"], s["stream"]))
                self.assertTrue(all(isinstance(t, int) for t in s["token_ids"]))
                self.assertEqual(len(s["token_ids"]), s["tokens"])
                self.assertEqual(
                    len(re.findall(r"[^\W\d_]+(?:[’'][^\W\d_]+)*", s["text"])), s["words"]
                )

    def test_tag_identity(self):
        for model in ("q4", "q06", "olmo"):
            baseline = json.loads((DATA / f"{model}_slots_meta.json").read_text(encoding="utf8"))
            for suffix in ("direct", "axes", "relay", "pulse"):
                meta = json.loads((DATA / f"{model}_{suffix}_meta.json").read_text(encoding="utf8"))
                self.assertEqual(meta["revision"], baseline["revision"])
                self.assertEqual(meta["directions"], baseline["local"])

    def test_pulse_schedule(self):
        for model in ("q4", "q06", "olmo"):
            probes = list(read(DATA / f"{model}_pulse_tokens.jsonl"))
            self.assertEqual(len(probes), 16)
            for probe in probes:
                codes = {}
                for q in probe["items"]:
                    raw = q["segments"]
                    kinds = q["kinds"]
                    self.assertEqual(len(raw), len(kinds))
                    tags = []
                    for i, (piece, kind) in enumerate(zip(raw, kinds)):
                        if kind in ("0", "1"):
                            self.assertEqual(kinds[i - 1], "pre" + kind)
                            self.assertEqual(len(piece), 1)
                            self.assertEqual(len(raw[i - 1]), 1)
                            self.assertEqual(codes.setdefault(piece[0], kind), kind)
                            tags.append(kind)
                    self.assertEqual(tags, list("100" if q["task"] == "who" else "011"))
                self.assertEqual(len(codes), 4)

    def test_assembly(self):
        for filename in ("contrasts", "lookup"):
            with (DATA / f"{filename}.csv").open(encoding="utf8") as f:
                for row in csv.DictReader(f):
                    self.assertAlmostEqual(
                        float(row["mean"]), (float(row["cue0"]) + float(row["cue1"])) / 2, places=10
                    )


if __name__ == "__main__":
    unittest.main()
