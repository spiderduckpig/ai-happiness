"""Check that every record is reachable, unedited and scored from the correct logits."""

import json
import re
import unittest
from math import exp
from pathlib import Path
from statistics import fmean

import background
import build_reader as build
import length_check

P = Path(__file__).resolve().parent


class Book(unittest.TestCase):
    def test_pages(self):
        html = (P / "index.html").read_text("utf8")
        self.assertEqual(len(re.findall(r"<script\b", html)), 2)
        self.assertNotIn(" src=", html)
        raw = re.search(
            r'<script type="application/json" id="archive">(.+?)</script>', html
        )
        rendered = json.loads(raw.group(1))
        self.assertEqual(rendered, build.bundle())
        self.assertEqual((P / "SCENES.md").read_text("utf8"), build.anthology(rendered))
        self.assertEqual(72, (P / "SCENES.md").read_text("utf8").count("### "))
        passages = []
        for b, (source, reader) in enumerate(build.FILES):
            expected = {}
            for row in build.read(source):
                m = (
                    row["id"],
                    row.get("seed"),
                    row.get("order"),
                    row.get("target") if b == 2 else None,
                    row["condition"],
                )
                self.assertNotIn(m, expected)
                expected[m] = row
            scores = {}
            for row in build.read(reader):
                if row["task"] != "joy":
                    continue
                m = (
                    row["id"],
                    row.get("seed"),
                    row.get("note_order"),
                    row.get("target"),
                    row["condition"],
                )
                a, b0 = exp(row["logit_a"]), exp(row["logit_b"])
                scores.setdefault(m, []).append((b0 if row["order"] else a) / (a + b0))
            for scene in rendered["books"][b]:
                for take in scene["takes"]:
                    for cond, entry in take["entries"].items():
                        m = (
                            scene["id"],
                            take["seed"],
                            take["order"],
                            take["target"] if b == 2 else None,
                            cond,
                        )
                        x = expected.pop(m)
                        self.assertEqual(x["text"], entry["text"])
                        self.assertEqual(x["prompt"], rendered["prompts"][entry["p"]])
                        self.assertEqual(x.get("target"), take["target"])
                        self.assertEqual(x.get("writer"), take["writer"])
                        self.assertEqual(x["stream"], take["stream"])
                        self.assertEqual(len(scores[m]), 2)
                        self.assertAlmostEqual(fmean(scores[m]), entry["joy"], 7)
                        passages.append(x["text"])
            self.assertFalse(expected)
        self.assertEqual((len(passages), len(set(passages))), (2016, 1887))

    def test_restored_context(self):
        cases = [x for model in ("q4", "q06", "olmo") for x in background.read(model)]
        self.assertEqual(len(cases), 96)
        self.assertTrue(all(x["isolated"] > 0 and x["background"] > 0 for x in cases))
        self.assertTrue(all(x["state_add"] > 0 > x["name_add"] for x in cases))
        self.assertEqual(sum(x["state"] > 0 > x["name"] for x in cases), 95)
        small = [x for x in cases if x["task"] == "what" and x["model"] == "q06"]
        self.assertEqual(sum(x["name_add"] < 0 < x["last_name"] for x in small), 16)

    def test_lengths(self):
        pairs = length_check.get()
        self.assertEqual(len(pairs), 96)
        for keep, n, positive, change in [
            (lambda x: True, 24, 23, 0.1646),
            (lambda x: abs(x["words"]) <= 2, 18, 15, 0.1450),
            (lambda x: max(x["words"], x["tokens"]) < 0, 23, 21, 0.1602),
        ]:
            z = length_check.by_scene([x for x in pairs if keep(x)], "masked")
            self.assertEqual((len(z), sum(t > 0 for t in z)), (n, positive))
            self.assertAlmostEqual(fmean(z), change, 4)


if __name__ == "__main__":
    unittest.main()
