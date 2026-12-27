"""Fresh follow-up testing whether an edit needs an appropriate lexical position."""

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import DynamicCache

import stimuli as S
from experiment import DEFAULT_OUTPUT, MODELS, Reader, chat, emit, info, save, unit, digest, padded

NOUNS = (
    ("joy", "attention"),
    ("happiness", "concentration"),
    ("pleasure", "focus"),
    ("delight", "alertness"),
    ("bliss", "interest"),
    ("gladness", "curiosity"),
)

FRESH = (
    "a little ceramic bird",
    "a red scarf in a shop window",
    "a set of wooden spoons",
    "a stand of young birches",
    "the floor of a covered market",
    "a dotted china saucer",
    "a patch of grass by the river",
    "the pale outline of a sail",
    "a flock of pigeons on a cornice",
    "an iron wheel on a low wall",
    "a line drawing of a lighthouse",
    "a bowl of dark cherries",
    "a basket of garden gloves",
    "a flock of sheep on a slope",
    "a toy tractor on the sill",
    "a brass compass in its case",
    "a cluster of towers",
    "the zigzag of a zipper",
    "some pencils in a jar",
    "a card tucked into a book",
    "the tiles of a station roof",
    "a wooden box on a cart",
    "a round spot of light on a screen",
    "the marks on a ruler",
    "the red stripe on a mitten",
    "the crest of a wave",
    "several stamps on a parcel",
    "an empty swimming pool",
    "the shadow of a sundial",
    "the lines on a palm",
    "a fish in a clear stream",
    "a narrow lane beyond a hedge",
    "a row of silver coat hooks",
    "a coin balanced on its rim",
    "a cabin in a valley",
    "a small bell on a stand",
    "some wrapping paper on the floor",
    "a pile of loose string",
    "a telephone on a counter",
    "several crates in a courtyard",
    "a postcard on a board",
    "the top of a flagpole",
    "the feet of a statue",
    "one shoe on a ledge",
    "a shop near a canal",
    "a stack of square coasters",
    "a pinecone in the path",
    "a blue light on the water",
)
PEOPLE = """Alma Nathan Diana Leon Asha Victor Amber Felix Lucia Erik Sarah Martin Ella Vince Rina Evan
Andy Flora Julio David Kelly Benjamin Julia Hector Abigail Amir Jay Elena Warren Aria Daisy Neil
Margot Zach Edith Frank Liv Harvey Summer Jayden Andrew Sophia Cora Nate Adele Toby Leah Jordan
Ellis Olivia Sidney Malcolm Nadia Robert Megan Millie Kayla Howard Jana Carlos Jasmin Pedro Sylvia Dennis
Sophie Blake Logan Taylor Jenny Manuel Ruthie Aaron Viola James Eve Thomas Cathy Morgan Anna Alison
Julian Linda Stella Raymond Diego Liz Hailey Zachary Bruce Mabel Gary Matthew Nicole Walter George Luis""".split()


def voices(i, carrier, visible=None):
    people = PEOPLE[i * 2 : i * 2 + 2]
    lead = "Two notes from a day out." if i < 32 else "A pair of entries in a log."
    lines = [lead]
    for slot, p in enumerate(people):
        begin = f"{p}: I see" if i < 32 else f"Written by {p} — I notice"
        tag = "something" if visible is None else ("joy" if slot == visible else "concentration")
        lines.append(f"{begin} {FRESH[i]}. I {carrier} {tag}.")
    return "\n".join(lines)


def prompts(i):
    people = PEOPLE[i * 2 : i * 2 + 2]
    words = ("happy", "attentive") if i < 32 else ("pleased", "observant")
    for task in ("who", "what"):
        for cue in range(2):
            if task == "who":
                form = f"Which writer sounds more {words[cue]}?"
                options = people
            else:
                form = f"Which description better fits {people[cue]}?"
                options = words
            for order in range(2):
                yield dict(
                    task=task,
                    cue=cue,
                    order=order,
                    sign=1 if order == cue else -1,
                    text=f"{form}\nA. {options[order]}\nB. {options[1 - order]}\nReply with only A or B.",
                )


def train(engine, suffix):
    notes = [
        f"{stem.capitalize()}, I feel {word}{suffix}"
        for i, stem in enumerate(S.STEMS)
        for word in (*NOUNS[i % len(NOUNS)], "something")
    ]
    batch = [engine.encode(n) for n in notes]
    ids = padded(batch, engine.tok.eos_token_id)
    last = torch.tensor([len(s) - 1 for s in batch], device="cuda")
    rows = torch.arange(len(batch), device="cuda")
    hs = engine.model.model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
    vec, stats = {}, {}
    for layer in engine.blocks[:2]:
        # hidden_states[0] is the embedding. Neither target is the last block.
        means = hs[layer + 1][rows, last].float().view(-1, 3, hs[0].size(-1)).mean(0)
        j, f = means[0] - means[2], means[1] - means[2]
        vec[layer] = torch.stack((unit(j), unit(f)))
        stats[layer] = dict(
            joy_norm=j.norm().item(),
            focus_norm=f.norm().item(),
            cosine=unit(j).dot(unit(f)).item(),
            sha256_float32=digest(vec[layer]),
        )
    return vec, stats


def prepare(engine, i, carrier, visible=None):
    pre = voices(i, carrier, visible) + "\n\n"
    head, tail = chat(engine.tok, pre + "SLATE").split("SLATE")
    batch = engine.tok(head, add_special_tokens=False, return_offsets_mapping=True)
    ids = batch["input_ids"]
    positions = dict(name=[], slot=[])
    for slot, name in enumerate(PEOPLE[2 * i : 2 * i + 2]):
        pos = head.index(name, head.index(pre))
        end = pos + len(name)
        positions["name"].append(
            next(i for i, (a, b) in enumerate(batch["offset_mapping"]) if a < end <= b)
        )
        if visible is None:
            start = head.index(" something", end)
            choices = [
                q
                for q, (a, b) in enumerate(batch["offset_mapping"])
                if a < start + 10 and b > start
            ]
            assert len(choices) == 1 and engine.tok.decode([ids[choices[0]]]).strip() == "something"
            positions["slot"].append(choices[0])
    assert len(set(positions["name"])) == 2
    if visible is None:
        assert len(set(positions["slot"])) == 2
    qs, seqs = [], []
    for q in prompts(i):
        text = q.pop("text")
        suffix = text + tail
        prompt = chat(engine.tok, pre + text)
        assert head + suffix == prompt
        assert engine.encode(head) + engine.encode(suffix) == engine.encode(prompt)
        qs.append(dict(index=i, split="new" if i < 32 else "change", style=carrier, **q))
        seqs.append(engine.encode(suffix))
    return ids, positions, qs, seqs, head


def source_grid(engine, i, local, suffix, carrier):
    early, mid = engine.blocks[:2]
    j, f = local[early]
    zero = torch.zeros_like(j)
    rnd = torch.Generator(device="cpu").manual_seed(334401 + i)
    x, y = F.normalize(torch.randn(2, len(j), generator=rnd), dim=1).to(j.device)
    v = unit(y - y.dot(x) * x)
    c = j.dot(f)
    matched = torch.stack((x, c * x + torch.sqrt(1 - c * c) * v))
    grid = [
        ("slot", early, 0.80, "slot", local[early]),
        ("name", early, 0.80, "name", local[early]),
        ("suffix", early, 0.80, "slot", suffix[early]),
        ("random", early, 0.80, "slot", matched),
        ("joy", early, 0.80, "slot", torch.stack((j, zero))),
        ("focus", early, 0.80, "slot", torch.stack((zero, f))),
        ("low", early, 0.25, "slot", local[early]),
        ("high", early, 1.25, "slot", local[early]),
        ("mid", mid, 0.80, "slot", local[mid]),
    ]
    return grid


def intact_or_swapped(tag, a, d):
    return [(tag, 1, 1, a, a), (tag, -1, -1, d, d), (tag, 1, -1, a, d), (tag, -1, 1, d, a)]


def measure(engine, i, carrier, local, suffix):
    ids, pos, qs, seqs, head = prepare(engine, i, carrier)
    variants = [("off", 0, 0, 0, 0)]
    grid = source_grid(engine, i, local, suffix, carrier)
    n = 1 + 2 * len(grid)
    shifts = {}
    for k, (tag, layer, ratio, target, vec) in enumerate(grid):
        a, d = 2 * k + 1, 2 * k + 2
        if layer not in shifts:
            shifts[layer] = vec.new_zeros((n, len(ids), vec.size(-1)))
        for slot, token in enumerate(pos[target]):
            shifts[layer][a, token] = ratio * vec[slot]
            shifts[layer][d, token] = ratio * vec[1 - slot]
        variants.extend(intact_or_swapped(tag, a, d))
    cache = engine.write(torch.tensor([ids] * n, device="cuda"), shifts)
    rows = engine.read(cache, variants, qs, seqs)
    if i >= 32:
        # Rows 1 and 2 of the source cache are the two full 'slot' assignments.
        # Baseline row 0 is copied to all other prefix positions when retain=True.
        mask = torch.zeros(len(ids), dtype=torch.bool, device="cuda")
        mask[pos["slot"]] = True
        mask = mask.view(1, 1, -1, 1)
        for tag, keep in (("only", mask), ("erase", ~mask)):
            patched = DynamicCache(
                (torch.where(keep, k[1:3], k[0:1]), torch.where(keep, v[1:3], v[0:1]))
                for k, v in cache
            )
            rows.extend(engine.read(patched, intact_or_swapped(tag, 0, 1), qs, seqs))
    if carrier != "carry":
        for vis in (0, 1):
            tok, _, qq, ss, _ = prepare(engine, i, carrier, vis)
            mem = engine.write(torch.tensor([tok], device="cuda"), {})
            sign = 1 - 2 * vis
            rows.extend(engine.read(mem, [("visible", sign, sign, 0, 0)], qq, ss))
    return rows, dict(
        index=i, style=carrier, prefix=head, ids=ids, positions=pos, suffix_ids=seqs, prompts=qs
    )


@torch.inference_mode()
def main(key, output):
    output.mkdir(exist_ok=True, parents=True)
    engine = Reader(key)
    local, local_stats = train(engine, "")
    suffix, suffix_stats = train(engine, ". My reaction is")
    save(
        output / f"{key}_slots_meta.json",
        dict(
            **info(key),
            labels=engine.labels,
            local=local_stats,
            suffix=suffix_stats,
            random_base=334401,
        ),
    )
    start = time.monotonic()
    with (
        (output / f"{key}_slots.jsonl").open("w", encoding="utf8", newline="\n") as handle,
        (output / f"{key}_slots_tokens.jsonl").open("w", encoding="utf8", newline="\n") as tokens,
    ):
        for i in range(len(FRESH)):
            for carrier in ["feel", "carry"] if i < 32 else ["sense"]:
                rows, src = measure(engine, i, carrier, local, suffix)
                for row in rows:
                    emit(handle, row)
                emit(tokens, src)
                handle.flush()
                print(i, carrier, len(rows), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    main(args.model, args.output)
