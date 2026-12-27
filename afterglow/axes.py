"""Paired word and code log odds from the same logits in the same forward pass."""

import argparse
from pathlib import Path

import torch
from transformers import DynamicCache

from experiment import DEFAULT_OUTPUT, MODELS, Reader, chat, emit, info, padded, save
from slots import train, intact_or_swapped

NAMES = (
    "Allen Deb Terry Mike Tim Martha Donald Lewis Isaac Matt Daniel Diane "
    "Liam Anthony Sandra Johnny Samuel Louis Albert Charlie Joan Larry Billy Ronald "
    "Jerry Josh Chris Jake Jason Lydia Wayne Michelle Alan Elliott Meg Douglas "
    "Keith Hannah Norman Wendy Tony Bryan Cameron Victoria Steven Jessica Natalie Edward"
).split()
SCENES = (
    "a snow globe on a desk",
    "a little motorboat tied to a dock",
    "the shadows of palm trees",
    "a model plane on a shelf",
    "an open box of paper clips",
    "a crane near a roof",
    "a round table in the garden",
    "a glass eye on a carved bird",
    "a ladder against a barn",
    "a clock above a doorway",
    "the rim of a broken pot",
    "a bag of apples near a door",
    "a row of prints in the sand",
    "a pile of books by a gate",
    "a light inside a tent",
    "a delicate silver chain",
    "a small mirror over a sink",
    "the handle of a plain umbrella",
    "a line of pines on a hill",
    "the corner of an old print",
    "a cart on a wooden pier",
    "the outline of a cloud",
    "a pair of brown gloves",
    "a flock of sheep on a path",
)
MODES = ("either", "word", "code", "before", "xy")
STATES = ("happy", "attentive")


def notes(i):
    rows = ["Here are two diary entries."]
    for name in NAMES[i * 2 : i * 2 + 2]:
        rows.append(f"{name}: I see {SCENES[i]}. I feel something.")
    return "\n".join(rows) + "\n\n"


def probes(i):
    people = NAMES[2 * i : 2 * i + 2]
    for mode in MODES:
        codes = ("X", "Y") if mode == "xy" else ("A", "B")
        instruction = {
            "code": "Reply with only the letter.",
            "word": "Reply with the word itself.",
        }.get(mode, "Reply with either the word itself or its letter.")
        for task in ("who", "what"):
            for cue in range(2):
                if task == "who":
                    question = f"Which writer sounds more {STATES[cue]}?"
                    words = people
                else:
                    question = f"Which description better fits {people[cue]}?"
                    words = STATES
                for order in range(2):
                    options = [words[order], words[1 - order]]
                    lines = [f"{c}. {w}" for c, w in zip(codes, options)]
                    body = lines + [question] if mode == "before" else [question] + lines
                    query = "\n".join(body + [instruction])
                    yield dict(
                        index=i,
                        style=mode,
                        task=task,
                        cue=cue,
                        order=order,
                        sign=1 if cue == order else -1,
                        question=query,
                        choices=[" " + w for w in (*codes, *options)],
                    )


def prepare(engine, i):
    pre = notes(i)
    head, tail = chat(engine.tok, pre + "SLATE").split("SLATE")
    source = engine.encode(head)
    token = engine.encode(" something")
    assert len(token) == 1
    positions = [j for j, w in enumerate(source) if w == token[0]]
    assert len(positions) == 2
    rows = []
    for q in probes(i):
        text = chat(engine.tok, pre + q["question"]) + "Answer:"
        seq = engine.encode(q["question"] + tail + "Answer:")
        assert engine.encode(text) == source + seq
        labels = [engine.encode(w) for w in q["choices"]]
        assert all(len(ids) == 1 for ids in labels)
        for w, ids in zip(q["choices"], labels):
            assert engine.encode(text + w) == source + seq + ids
        rows.append(dict(**q, ids=seq, labels=[ids[0] for ids in labels]))
    return dict(index=i, prefix=head, ids=source, positions=positions, items=rows)


def score(engine, src, layer, vec):
    shifts = vec.new_zeros((3, len(src["ids"]), len(vec[0])))
    for slot, p in enumerate(src["positions"]):
        shifts[1, p] = 0.80 * vec[slot]
        shifts[2, p] = 0.80 * vec[1 - slot]
    cache = engine.write(torch.tensor([src["ids"]] * 3, device="cuda"), {layer: shifts})
    arms = [("off", 0, 0, 0, 0), *intact_or_swapped("slot", 1, 2)]
    work = [(q, arm) for q in src["items"] for arm in arms]
    for start in range(0, len(work), 80):
        batch = work[start : start + 80]
        ki, vi = torch.tensor([arm[3:] for _, arm in batch], device="cuda").T
        mem = DynamicCache((k[ki], v[vi]) for k, v in cache)
        ids = padded([q["ids"] for q, _ in batch], engine.tok.eos_token_id)
        last = torch.tensor([len(q["ids"]) - 1 for q, _ in batch], device="cuda")
        hs = engine.model.model(
            input_ids=ids, past_key_values=mem, use_cache=True
        ).last_hidden_state
        z = hs[torch.arange(len(batch), device="cuda"), last].float() @ engine.out.T
        labels = torch.tensor([q["labels"] for q, _ in batch], device="cuda")
        vals = z.gather(1, labels)
        raw = torch.cat([vals, z.logsumexp(1, keepdim=True)], dim=1).cpu().tolist()
        for (q, arm), nums in zip(batch, raw):
            fields = {k: q[k] for k in ("index", "style", "task", "cue", "order", "sign")}
            yield dict(
                **fields,
                k=arm[1],
                v=arm[2],
                code_a=nums[0],
                code_b=nums[1],
                word_a=nums[2],
                word_b=nums[3],
                log_partition=nums[4],
            )


@torch.inference_mode()
def main(key, output):
    engine = Reader(key)
    layer = engine.blocks[0]
    vectors, stats = train(engine, "")
    output.mkdir(exist_ok=True, parents=True)
    save(
        output / f"{key}_axes_meta.json",
        dict(**info(key), block=layer, ratio=0.80, directions=stats),
    )
    with (
        (output / f"{key}_axes.jsonl").open("w", encoding="utf8", newline="\n") as out,
        (output / f"{key}_axes_tokens.jsonl").open("w", encoding="utf8", newline="\n") as audit,
    ):
        for i in range(len(SCENES)):
            source = prepare(engine, i)
            for row in score(engine, source, layer, vectors[layer]):
                emit(out, row)
            emit(audit, source)
            print(key, i, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    main(args.model, args.output)
