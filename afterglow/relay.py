"""Toggle access to the original note cache while reading each successive span."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import torch
from transformers import DynamicCache

import axes
import direct
from experiment import DEFAULT_OUTPUT, MODELS, Reader, chat, emit, info, save
from slots import train

NEW = (
    "a stack of bowls near a sink",
    "an owl carved from cedar",
    "a stone wall across a meadow",
    "an ink drawing of a swallow",
    "a paper star on a string",
    "a pale line on a bowling lane",
    "a little wooden windmill",
    "a square panel of glass",
    "a climbing rose on a shed",
    "a road sign with two arrows",
    "a pine branch across a path",
    "a line of hooks on a board",
    "a bench at the top of the hill",
    "a pair of shoes on a mat",
    "stripes on the wing of a moth",
    "the outline of a brown stain",
    "a pad of yellow paper",
    "a low rail along a ramp",
    "a brass band on a barrel",
    "the end of a wooden ruler",
    "a green awning over a cafe",
    "a glass block in a wall",
    "a stand of canes by a pond",
    "a waterfall under a bridge",
)
STATES = ("happy", "attentive")
ARMS = [(1, 1), (-1, -1), (1, -1), (-1, 1)]
SCHEDULES = list(product((0, 1), repeat=3))


def prompts(engine, i):
    names = [direct.NAMES[2 * i], axes.NAMES[2 * ((i + 7) % 24) + 1]]
    pre = (
        "Two people describe the same scene.\n"
        + "".join(f"{name}: I notice {NEW[i]}. I feel something.\n" for name in names)
        + "\n"
    )
    head, tail = chat(engine.tok, pre + "SLATE").split("SLATE")
    ids = engine.encode(head)
    token = engine.encode(" something")
    assert len(token) == 1
    pos = [j for j, w in enumerate(ids) if w == token[0]]
    assert len(pos) == 2
    items = []
    for task, cue, order, style in product(
        ("who", "what"), range(2), range(2), ("after", "before")
    ):
        if task == "who":
            question = f"Which writer sounds more {STATES[cue]}?\n"
            words = names
        else:
            question = f"Which description better fits {names[cue]}?\n"
            words = STATES
        options = f"A. {words[order]}\nB. {words[1 - order]}\n"
        last = "Reply with only A or B."
        segments = [question, options] if style == "after" else [options, question]
        text = "".join(segments) + last
        seqs = [engine.encode(s) for s in segments + [last + tail]]
        assert ids + sum(seqs, []) == engine.encode(chat(engine.tok, pre + text))
        items.append(
            dict(
                index=i,
                task=task,
                cue=cue,
                order=order,
                style=style,
                sign=(-1) ** (cue + order),
                prompt=text,
                segments=seqs,
            )
        )
    return dict(index=i, prefix=head, ids=ids, positions=pos, items=items)


def readout(engine, hidden, rows):
    z = hidden[:, -1].float() @ engine.out.T
    ab = z[:, engine.labels]
    mass = (ab.logsumexp(1) - z.logsumexp(1)).exp()
    for row, (a, b, m) in zip(rows, torch.cat((ab, mass[:, None]), dim=1).cpu().tolist()):
        q, schedule, k, v = row
        headers = {key: q[key] for key in ("index", "task", "style", "cue", "order", "sign")}
        yield dict(
            **headers, access=schedule, k=k, v=v, logit_a=a, logit_b=b, log_odds=a - b, ab_mass=m
        )


def read(engine, source, n, items):
    rows, unsplit, gates = [], [], []
    for q in items:
        for k, v in ARMS:
            unsplit.append((q, "full", k, v))
            for s in SCHEDULES:
                rows.append((q, "".join(map(str, s)), k, v))
                gate = list(s) if q["style"] == "after" else [s[1], s[0], s[2]]
                # Access bits in saved data always mean question, options, tail in that order.
                gates.append(
                    [[1 if x == 1 else 2 for x in (k, v)] if bit else [0, 0] for bit in gate]
                )
        rows.append((q, "off", 0, 0))
        gates.append([[0, 0]] * 3)
        unsplit.append((q, "full", 0, 0))
    idx = torch.tensor(gates, device="cuda")

    def patched(k, v, seg, layer):
        k, v = k[idx[:, seg, 0]], v[idx[:, seg, 1]]
        if seg == 0:
            return k, v
        # Preserve every preceding suffix entry. Only the note prefix is replaced.
        pk, pv = prior[layer]
        return torch.cat([k, pk[:, :, n:]], dim=2), torch.cat([v, pv[:, :, n:]], dim=2)

    prior = None
    for seg in range(3):
        ids = torch.tensor([row[0]["segments"][seg] for row in rows], device="cuda")
        cache = DynamicCache(patched(k, v, seg, l) for l, (k, v) in enumerate(source))
        result = engine.model.model(input_ids=ids, past_key_values=cache, use_cache=True)
        prior = list(result.past_key_values)
    yield from readout(engine, result.last_hidden_state, rows)
    # Compare to a direct read of the whole question without segment boundaries.
    ids = torch.tensor([sum(row[0]["segments"], []) for row in unsplit], device="cuda")
    ki, vi = torch.tensor([(k % 3, v % 3) for _, _, k, v in unsplit], device="cuda").T
    cache = DynamicCache((k[ki], v[vi]) for k, v in source)
    full = engine.model.model(input_ids=ids, past_key_values=cache, use_cache=True)
    yield from readout(engine, full.last_hidden_state, unsplit)


@torch.inference_mode()
def main(key, output):
    engine = Reader(key)
    output.mkdir(parents=True, exist_ok=True)
    layer = engine.blocks[0]
    vectors, stats = train(engine, "")
    vec = vectors[layer]
    save(
        output / f"{key}_relay_meta.json",
        dict(**info(key), block=layer, ratio=0.80, directions=stats, labels=engine.labels),
    )
    stimuli = [prompts(engine, i) for i in range(len(NEW))]
    with (
        (output / f"{key}_relay.jsonl").open("w", encoding="utf8", newline="\n") as out,
        (output / f"{key}_relay_tokens.jsonl").open("w", encoding="utf8", newline="\n") as audit,
    ):
        for probe in stimuli:
            n = len(probe["ids"])
            shifts = vec.new_zeros((3, n, len(vec[0])))
            for slot, p in enumerate(probe["positions"]):
                shifts[1, p] = 0.80 * vec[slot]
                shifts[2, p] = 0.80 * vec[1 - slot]
            source = engine.write(torch.tensor([probe["ids"]] * 3, device="cuda"), {layer: shifts})
            batches = defaultdict(list)
            for q in probe["items"]:
                batches[tuple(map(len, q["segments"]))].append(q)
            for items in batches.values():
                for start in range(0, len(items), 4):
                    for row in read(engine, source, n, items[start : start + 4]):
                        emit(out, row)
            emit(audit, probe)
            print(key, probe["index"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    main(args.model, args.output)
