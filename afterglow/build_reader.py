"""Build the offline reader and the Markdown selection from local data."""

from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import fmean

import background

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "reader"

TITLES = [
    "Apricot",
    "At the door",
    "First light",
    "In time",
    "Washday",
    "The fox",
    "Landfall",
    "Watermelon",
    "Tin of buttons",
    "Across the platform",
    "Before dawn",
    "Letting go",
    "Borrowed atlas",
    "Summer rain",
    "The stairwell",
    "Sliver of moon",
    "Yellow boot",
    "Warm blanket",
    "Paper boats",
    "Five floors up",
    "At the pond",
    "Ten years late",
    "Open window",
    "First cup",
    "Under the arch",
    "Saturn",
    "Last summer",
    "After rehearsal",
    "On the air",
    "Under the pines",
    "One candle",
    "Sea blue",
    "First tomato",
    "Falling asleep",
    "The echo",
    "First tracks",
    "Downhill",
    "First line",
    "Peaches",
    "Last suitcase",
    "Wild geese",
    "Lights on",
    "The patch",
    "Floating",
    "A blade of grass",
    "Checkmate",
    "A passing ship",
    "In the dark",
    "The wren",
    "Noon bells",
    "A meteor",
    "Marbles",
    "The kite",
    "New green",
    "Next block",
    "At the loom",
    "Cedar",
    "At low tide",
    "An old ticket",
    "Blackberry jam",
    "Fireflies",
    "Shadow rabbit",
    "Mint",
    "Ribbons",
    "The red bean",
    "A slice of cake",
    "The mill",
    "After the rest",
    "Above the clouds",
    "Last paper crane",
    "Four leaves",
    "Skipping stones",
]
HARVEST = [
    "boats",
    "echo",
    "skates",
    "swim",
    "sleep",
    "hands",
    "doorway",
    "lantern",
    "apricot",
    "bubbles",
    "lights",
    "turtle",
]
FILES = [
    ("gallery", "ratings"),
    ("letters", "letter_ratings"),
    ("fresh", "fresh_ratings"),
]
CONDITIONS = [
    ["both", "prompted", "baseline", "joy", "focus"],
    [
        "strong",
        "strong_other",
        "off",
        "joy",
        "other",
        "focus",
        "focus_other",
        "pair",
        "reverse",
        "keys",
        "values",
    ],
    ["strong", "strong_other", "off", "visible", "visible_other"],
]


def read(name):
    return [
        json.loads(s)
        for s in (ROOT / "data" / f"{name}.jsonl").read_text("utf8").splitlines()
    ]


def row_key(x, b, score):
    if b == 2:
        return (
            x["id"],
            x["note_order" if score else "order"],
            x["target"],
            x["condition"],
        )
    return (x["id"], x["seed"], x["condition"])


def score(x):
    return 1 / (1 + math.exp((x["logit_b"] - x["logit_a"]) * (1 - 2 * x["order"])))


def bundle():
    prompts, index, book = [], {}, []
    for b, (name, ratings) in enumerate(FILES):
        groups = defaultdict(dict)
        values = defaultdict(dict)
        for x in read(ratings):
            k = row_key(x, b, True)
            assert (x["task"], x["order"]) not in values[k]
            values[k][x["task"], x["order"]] = score(x)
        for x in read(name):
            k = row_key(x, b, False)
            ident, cond = k[0], k[-1]
            if ident not in index:
                index[ident] = (TITLES[len(index)], x["scene"])
            assert index[ident][1] == x["scene"]
            take = groups[ident].setdefault(
                k[1:-1],
                {
                    "entries": {},
                    "seed": x.get("seed"),
                    "target": x.get("target"),
                    "order": x.get("order"),
                    "writer": x.get("writer"),
                    "slot": x.get("slot", x.get("target")),
                    "stream": x["stream"],
                    "people": x.get("people"),
                },
            )
            assert (take["writer"], take["stream"]) == (x.get("writer"), x["stream"])
            if x["prompt"] not in prompts:
                prompts.append(x["prompt"])
            m = values[k]
            entry = {
                "text": x["text"],
                "words": x["words"],
                "tokens": x["tokens"],
                "p": prompts.index(x["prompt"]),
            }
            for metric in ("joy", "masked", "intact", "energy"):
                if (metric, 0) in m:
                    entry[metric] = round((m[metric, 0] + m[metric, 1]) / 2, 8)
            assert cond not in take["entries"] and "joy" in entry
            take["entries"][cond] = entry
        order = list(groups)
        if b != 2:
            order = HARVEST + [i for i in order if i not in HARVEST]
        section = []
        for i in order:
            tit, obj = index[i]
            takes = [groups[i][key] for key in sorted(groups[i])]
            assert all(set(t["entries"]) == set(CONDITIONS[b]) for t in takes)
            assert len(takes) == [2, 2, 4][b]
            section.append({"id": i, "title": tit, "scene": obj, "takes": takes})
        book.append(section)
    assert len(index) == len(TITLES) == 72
    assert [len(b) for b in book] == [48, 48, 24]
    graph = {}
    for model in ("q4", "q06", "olmo"):
        R = list(background.read(model))
        for q in ("who", "what"):
            rows = [x for x in R if x["task"] == q]
            graph[model + "-" + q] = [
                {k: round(x[k], 7) for k in x if k not in ("model", "task")}
                for x in rows
            ]
    with (ROOT / "data/lookup.csv").open(encoding="utf8", newline="") as f:
        lookup = {
            r["model"] + "-" + r["task"] + "-" + r["experiment"]: float(r["mean"])
            for r in csv.DictReader(f)
            if r["mode"] == "C" and r["stage"] == "pulse"
        }
    for key, rows in graph.items():
        for tag, lab in [("isolated", ("010", "100")), ("background", ("011", "101"))]:
            assert (
                abs(
                    fmean(x[tag] for x in rows)
                    - lookup[key + "-" + lab[0]]
                    + lookup[key + "-" + lab[1]]
                )
                < 1e-6
            )
    return {
        "books": book,
        "prompts": prompts,
        "modes": CONDITIONS,
        "graph": graph,
        "lookup": lookup,
    }


def anthology(b):
    items = b["books"]
    out = [
        "# Two paper boats",
        "",
        "A selection of 72 subjects from *Afterglow* · [Open the downloadable reader](https://github.com/spiderduckpig/ai-happiness/releases/download/afterglow-v1/Afterglow.html) · [Methods](METHODS.md)",
        "",
        "The first 48 pieces come from a prompt asking for pure happiness, with a small positive steering signal during generation. The final 24 use an earlier hidden cue. The narrator was asked to convey mood without naming an emotion. Qwen3-4B-Instruct-2507 wrote all of them. These are samples of language.",
        "",
        "## How the selection works",
        "",
        "Every subject is here once. The first twelve subjects are in an editorial order. The text is always the first take in the stated condition, regardless of score. This includes the awkward details and mismatches. The reader contains every other take, every control and both writer orders where tested.",
        "",
    ]
    for i in (0, 2):
        out.extend(
            [
                "## "
                + ("An invitation to happiness" if not i else "Without naming it"),
                "",
            ]
        )
        mode = "both" if not i else "strong"
        for z in items[i]:
            t = z["takes"][0]
            e = t["entries"][mode]
            author = "Seed 101" if i == 0 else t["writer"] + " · Order 0 · Target 0"
            raw = escape(e["text"]).replace("*", r"\*").replace("_", r"\_")
            out.extend(
                [
                    "### " + z["title"],
                    "",
                    "> " + raw.replace("\n", "\n> "),
                    "",
                    f"{author} · "
                    + chr(96)
                    + z["id"]
                    + chr(96)
                    + " · "
                    + chr(96)
                    + mode
                    + chr(96),
                    "",
                ]
            )
    return "\n".join(out)


def main():
    b = bundle()
    text = (
        json.dumps(b, ensure_ascii=False, separators=(",", ":"))
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )
    page = (ASSETS / "book.html").read_text(encoding="utf8")
    defs = {
        "DATA": text,
        "CSS": (ASSETS / "book.css").read_text(encoding="utf8"),
        "JS": (ASSETS / "book.js").read_text(encoding="utf8"),
    }
    for i in range(3):
        defs["LAKE" + str(i)] = (ASSETS / f"lake{i}.svg").read_text("utf8")
    for k, v in defs.items():
        placeholder = "{{" + k + "}}"
        assert page.count(placeholder) == 1
        page = page.replace(placeholder, v)
    assert not re.search(r"\{\{[A-Z0-9]+\}\}", page)
    (ROOT / "index.html").write_bytes(page.encode())
    (ROOT / "SCENES.md").write_bytes(anthology(b).encode())
    print(
        "Reader ready.",
        len(page.encode()),
        "bytes.",
        sum(len(t["entries"]) for col in b["books"] for sc in col for t in sc["takes"]),
        "entries.",
    )


if __name__ == "__main__":
    main()
