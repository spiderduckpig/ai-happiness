"""Write in bfloat16. Restore the note cache token by token and read in float32."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from transformers import DynamicCache

import axes
import direct
from experiment import DEFAULT_OUTPUT, MODELS, Reader, chat, emit, info, save
from relay import ARMS, SCHEDULES, STATES, readout
from slots import train

NEW = (
    "a cat on a wooden fence",
    "a fish painted on a jar",
    "a hairpin by a window",
    "an acorn inside a cup",
    "a boat stranded on a bar of sand",
    "an iron lock on a bridge",
    "a trail marker on a tree trunk",
    "a portrait beside the fireplace",
    "a suitcase on a stone step",
    "a fallen kite by a pool",
    "a canoe ashore in the reeds",
    "a pair of thick black socks",
    "a water tower above a hill",
    "the cover of an exercise book",
    "a bucket near a well",
    "a rose bush in a planter",
)


def prompts(engine, i):
    names = [axes.NAMES[2 * i], direct.NAMES[2 * i + 1]]
    pre = (
        "Two notes from a walk.\n"
        + "".join(f"{name}: I see {NEW[i]}. I feel something.\n" for name in names)
        + "\n"
    )
    head, tail = chat(engine.tok, pre + "SLATE").split("SLATE")
    ids = engine.encode(head)
    token = engine.encode(" something")
    assert len(token) == 1
    pos = [j for j, w in enumerate(ids) if w == token[0]]
    assert len(pos) == 2
    terms = [engine.encode(" " + s) for s in (*names, *STATES)]
    assert all(len(t) == 1 for t in terms)
    roles = {t[0]: j // 2 for j, t in enumerate(terms)}  # 0 name, 1 state
    assert len(roles) == 4
    items = []
    for task, cue, order in product(("who", "what"), range(2), range(2)):
        if task == "who":
            question = f"Which writer sounds more {STATES[cue]}?"
            words = names
        else:
            question = f"Which description better fits {names[cue]}?"
            words = STATES
        text = question + f"\nA. {words[order]}\nB. {words[1 - order]}\nReply with only A or B."
        seq = engine.encode(text + tail)
        assert ids + seq == engine.encode(chat(engine.tok, pre + text))
        events = [(j, roles[w]) for j, w in enumerate(seq) if w in roles]
        assert [r for _, r in events] == ([1, 0, 0] if task == "who" else [0, 1, 1])
        segs = []
        kinds = []
        left = 0
        for j, r in events:
            assert j > left
            if j - 1 > left:
                segs.append(seq[left : j - 1])
                kinds.append("rest")
            segs.extend([seq[j - 1 : j], seq[j : j + 1]])
            kinds.extend(["pre" + str(r), str(r)])
            left = j + 1
        segs.append(seq[left:])
        kinds.append("rest")
        assert seq == sum(segs, [])
        items.append(
            dict(
                index=i,
                task=task,
                cue=cue,
                order=order,
                style="after",
                sign=(-1) ** (cue + order),
                prompt=text,
                segments=segs,
                kinds=kinds,
            )
        )
    return dict(index=i, prefix=head, ids=ids, positions=pos, items=items)


def compute(engine, src, source, items):
    n = len(src["ids"])
    rows, full, gates = [], [], []
    for q in items:
        for k, v in ARMS:
            full.append((q, "full", k, v))
            for code in [*("".join(map(str, s)) for s in SCHEDULES), "pre0", "pre1"]:
                rows.append((q, code, k, v))
                access = []
                for kind in q["kinds"]:
                    if code.startswith("pre"):
                        allowed = kind == code
                    else:
                        idx = int(kind) if kind in ("0", "1") else 2
                        allowed = code[idx] == "1"
                    access.append([k % 3, v % 3] if allowed else [0, 0])
                gates.append(access)
        rows.append((q, "off", 0, 0))
        gates.append([[0, 0]] * len(q["kinds"]))
        full.append((q, "full", 0, 0))
    indices = torch.tensor(gates, device="cuda")
    prior = None
    for seg in range(indices.shape[1]):
        ids = torch.tensor([r[0]["segments"][seg] for r in rows], device="cuda")
        cache_rows = []
        for layer, (k, v) in enumerate(source):
            ki, vi = k[indices[:, seg, 0]], v[indices[:, seg, 1]]
            if prior is not None:
                pk, pv = prior[layer]
                ki = torch.cat((ki, pk[:, :, n:]), dim=2)
                vi = torch.cat((vi, pv[:, :, n:]), dim=2)
            cache_rows.append((ki, vi))
        mem = DynamicCache(cache_rows)
        result = engine.model.model(input_ids=ids, past_key_values=mem, use_cache=True)
        prior = list(result.past_key_values)
    yield from readout(engine, result.last_hidden_state, rows)
    ids = torch.tensor([sum(r[0]["segments"], []) for r in full], device="cuda")
    ki, vi = torch.tensor([(k % 3, v % 3) for _, _, k, v in full], device="cuda").T
    mem = DynamicCache((k[ki], v[vi]) for k, v in source)
    out = engine.model.model(input_ids=ids, past_key_values=mem, use_cache=True)
    yield from readout(engine, out.last_hidden_state, full)


@torch.inference_mode()
def main(key, output):
    output.mkdir(parents=True, exist_ok=True)
    engine = Reader(key)
    layer = engine.blocks[0]
    vectors, stats = train(engine, "")
    vec = vectors[layer]
    save(
        output / f"{key}_pulse_meta.json",
        dict(
            **info(key),
            block=layer,
            ratio=0.80,
            directions=stats,
            labels=engine.labels,
            read_dtype="float32",
            read_backend="sdpa math",
            tf32=False,
        ),
    )
    sources = []
    for i in range(len(NEW)):
        src = prompts(engine, i)
        shifts = vec.new_zeros((3, len(src["ids"]), len(vec[0])))
        for slot, p in enumerate(src["positions"]):
            shifts[1, p] = 0.80 * vec[slot]
            shifts[2, p] = 0.80 * vec[1 - slot]
        written = engine.write(torch.tensor([src["ids"]] * 3, device="cuda"), {layer: shifts})
        sources.append((src, [(k.float(), v.float()) for k, v in written]))
    # We do not recompute or refit the interventions at higher precision.
    torch.backends.cuda.matmul.allow_tf32 = False
    engine.model.float()
    with (
        sdpa_kernel(SDPBackend.MATH),
        (output / f"{key}_pulse.jsonl").open("w", encoding="utf8", newline="\n") as out,
        (output / f"{key}_pulse_tokens.jsonl").open("w", encoding="utf8", newline="\n") as audit,
    ):
        for src, source in sources:
            groups = defaultdict(list)
            for q in src["items"]:
                groups[tuple(map(len, q["segments"]))].append(q)
            for items in groups.values():
                for start in range(0, len(items), 4):
                    for row in compute(engine, src, source, items[start : start + 4]):
                        emit(out, row)
            emit(audit, src)
            print(key, src["index"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    main(args.model, args.output)
