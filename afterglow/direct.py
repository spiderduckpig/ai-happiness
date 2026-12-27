"""Change the question format with the same hidden record and read both directions."""

import argparse
from pathlib import Path

import torch
from transformers import DynamicCache

from experiment import DEFAULT_OUTPUT, MODELS, Reader, chat, emit, info, save
from slots import train, intact_or_swapped

NAMES = """William Peter Karen Susan Michael Lisa Lori Patrick Charles Scott Judy Cindy
Harry Roger Nancy Janet Jennifer Bill Steve Angela Ryan Oliver Julie Rachel
Emily Margaret Tyler Mason Brandon Nina Barbara Lucas Gabriel Ethan Dorothy Marie
Christopher Richard Patricia Sally Sharon Philip Jacob Shirley Todd Barry Betty Donna""".split()
SCENES = (
    "a compass rose on a globe",
    "three ribbons around a pole",
    "the faintest trace of a rainbow",
    "a trail of bubbles in a glass",
    "a round mark on a stone",
    "a thin layer of frost on a railing",
    "a cart with one blue wheel",
    "a tall tower behind a tree",
    "the lid of a toolbox",
    "two pine trees near a house",
    "a brass hinge on a suitcase",
    "a little patch of moss",
    "an illustration of a steam engine",
    "a string of beads on a hook",
    "the moon over a factory",
    "a group of ducks on a river",
    "a small fan turning",
    "a row of glass houses",
    "a pebble with a hole in it",
    "an empty boat on the sand",
    "a wooden pattern on a fence",
    "a narrow stream below a dam",
    "a puddle of ink on paper",
    "the flag on a hotel roof",
)
STATES = ("happy", "attentive")
MODES = ("after", "before", "offered", "bare")


def notes(i, visible):
    lines = ["Two people describe the same scene."]
    for slot, name in enumerate(NAMES[2 * i : 2 * i + 2]):
        word = "something" if visible is None else ("joy" if slot == visible else "concentration")
        lines.append(f"{name}: I notice {SCENES[i]}. I feel {word}.")
    return "\n".join(lines) + "\n\n"


def variants(i, mode, task):
    people = NAMES[2 * i : 2 * i + 2]
    options = STATES if task == "what" else people
    for cue in range(2):
        if task == "what":
            question = f"Which description better fits {people[cue]}?"
            response = f"{people[cue]} feels"
        else:
            question = f"Which writer sounds more {STATES[cue]}?"
            response = "The writer is"
        for order in range(2) if mode != "bare" else [0]:
            a, b = options[order], options[1 - order]
            if mode in ("after", "before"):
                code = f"A. {a}\nB. {b}"
                body = "\n".join([question, code] if mode == "after" else [code, question])
                suffix = body + "\nReply with only A or B."
                answer = ""
                sign = 1 if cue == order else -1
                choices = ["A", "B"]
            else:
                offer = f" Choose between {a} and {b}." if mode == "offered" else ""
                suffix = question + offer + " Reply in one word."
                answer = response
                sign = 1 if cue == 0 else -1
                choices = [" " + x for x in options]
            yield dict(
                index=i,
                style=mode,
                task=task,
                cue=cue,
                order=order,
                sign=sign,
                question=suffix,
                answer_prefix=answer,
                alternatives=choices,
            )


def prepare(engine, i, visible):
    pre = notes(i, visible)
    head, tail = chat(engine.tok, pre + "SLATE").split("SLATE")
    ids = engine.encode(head)
    token = engine.encode(" something")
    assert len(token) == 1
    positions = [q for q, w in enumerate(ids) if w == token[0]]
    if visible is None:
        assert len(positions) == 2
    groups = {}
    for mode in MODES:
        for task in ("who", "what"):
            for q in variants(i, mode, task):
                prompt = chat(engine.tok, pre + q["question"]) + q["answer_prefix"]
                text = q["question"] + tail + q["answer_prefix"]
                seq = engine.encode(text)
                assert head + text == prompt and ids + seq == engine.encode(prompt)
                alternatives = [engine.encode(w) for w in q["alternatives"]]
                assert all(len(t) == 1 for t in alternatives)
                for w, t in zip(q["alternatives"], alternatives):
                    assert engine.encode(prompt + w) == ids + seq + t
                labels = tuple(w[0] for w in alternatives)
                q["labels"] = labels
                groups.setdefault(labels, []).append((q, seq))
    return ids, positions, head, groups


def expand(k, keep):
    # Row 0 is unmodified. Rows 1 and 2 contain opposite assignments.
    return torch.cat((k, torch.where(keep, k[1:3], k[:1]), torch.where(keep, k[:1], k[1:3])))


def measure(engine, i, layer, vec, visible):
    ids, pos, head, groups = prepare(engine, i, visible)
    if visible is None:
        shifts = vec.new_zeros((3, len(ids), vec.size(1)))
        for p, token in enumerate(pos):
            shifts[1, token] = 0.80 * vec[p]
            shifts[2, token] = 0.80 * vec[1 - p]
        source = engine.write(torch.tensor([ids] * 3, device="cuda"), {layer: shifts})
        keep = torch.zeros(len(ids), dtype=torch.bool, device="cuda")
        keep[pos] = True
        keep = keep.view(1, 1, -1, 1)
        memory = DynamicCache((expand(k, keep), expand(v, keep)) for k, v in source)
        arms = [("off", 0, 0, 0, 0)]
        arms.extend(intact_or_swapped("slot", 1, 2))
        arms.extend(intact_or_swapped("only", 3, 4))
        arms.extend(intact_or_swapped("erase", 5, 6))
    else:
        sign = 1 - 2 * visible
        memory = engine.write(torch.tensor([ids], device="cuda"), {})
        arms = [("visible", sign, sign, 0, 0)]
    rows = []
    provenance = dict(index=i, visible=visible, prefix=head, ids=ids, positions=pos, items=[])
    for labels, batch in groups.items():
        engine.labels = list(labels)
        qs, seqs = zip(*batch)
        provenance["items"].extend(dict(**q, ids=s) for q, s in batch)
        coded = [{k: q[k] for k in ("index", "style", "task", "cue", "order", "sign")} for q in qs]
        rows.extend(engine.read(memory, arms, coded, seqs))
    return rows, provenance


@torch.inference_mode()
def main(key, output):
    engine = Reader(key)
    layer = engine.blocks[0]
    vectors, stats = train(engine, "")
    output.mkdir(exist_ok=True, parents=True)
    save(
        output / f"{key}_direct_meta.json",
        dict(**info(key), block=layer, ratio=0.80, directions=stats),
    )
    with (
        (output / f"{key}_direct.jsonl").open("w", encoding="utf8", newline="\n") as out,
        (output / f"{key}_direct_tokens.jsonl").open("w", encoding="utf8", newline="\n") as audit,
    ):
        for i in range(len(SCENES)):
            for visible in (None, 0, 1):
                rows, src = measure(engine, i, layer, vectors[layer], visible)
                emit(audit, src)
                for row in rows:
                    emit(out, row)
            print(key, i, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    main(args.model, args.output)
