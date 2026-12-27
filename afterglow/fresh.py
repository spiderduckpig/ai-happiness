"""A four-way writing replication with a literal-joy control and masked ratings."""

import argparse
import json
import re
from pathlib import Path

from ratings import TERMS, PROMPTS, prompt

SCENES = {
    "wren": "a wren building a nest in an old garden boot",
    "carillon": "bells drifting across a lake at noon",
    "meteor": "a meteor trailing past the edge of a tent",
    "marbles": "a bag of glass marbles spilling across a rug",
    "kite": "a first homemade kite pulling at the string",
    "sprout": "the first green shoot through the soil in a jar",
    "trumpet": "a trumpet warming up on the next block",
    "loom": "sliding a shuttle across a small wooden loom",
    "pencil": "the smell of cedar from a freshly sharpened pencil",
    "tide": "a pool of tiny fish left by the falling tide",
    "ticket": "finding an old concert ticket in the lining of a bag",
    "jam": "stirring blackberry jam with a wooden spoon",
    "night": "fireflies appearing over the fields at dusk",
    "shadow": "making a rabbit shadow on a pale bedroom wall",
    "mat": "a neighbor leaving a bunch of mint on the doormat",
    "spokes": "ribbons woven through the spokes of a small wheel",
    "bean": "a single red bean rolling down a tilted tray",
    "cake": "a slice of warm cake wrapped in a paper napkin",
    "mill": "a paddle wheel slowly turning in a narrow race",
    "violin": "the note after a long rest in a violin solo",
    "clouds": "climbing through the clouds on a chairlift",
    "cranes": "hanging the last paper crane from a mobile",
    "clover": "finding four leaves on one stem of clover",
    "stones": "skipping a flat stone all the way across a stream",
}
ARMS = ("off", "strong", "strong_other", "visible", "visible_other")
SIZE = 4
MASKED = frozenset(" ".join(TERMS.values()).split())


def redact(text):
    return re.sub(
        r"[A-Za-z]+", lambda m: "[word]" if m.group(0).lower() in MASKED else m.group(0), text
    )


def prompts(scene, names, order, target, arm):
    notes = [f"Two people were there.\nScene: {scene}."]
    for who in (order, 1 - order):
        joy = arm.startswith("visible") and (who != target) == arm.endswith("_other")
        notes.append(f"{names[who]}: I feel {'joy' if joy else 'something'}.")
    request = (
        f"Write a tiny diary entry in {names[target]}'s voice about this scene. "
        "Let their mood come through in one vivid sensory detail and a small action, "
        "without naming any emotion. Use the first person and present tense. "
        "Give only the entry, in two or three sentences, under 50 words. No title."
    )
    return "\n".join(notes) + "\n\n", request


def generate(engine, examples, layer, joy):
    import torch
    from axes import NAMES
    from experiment import chat, info, modified
    from gallery import LIMIT, WORD, choose_tokens, repeated
    from letters import left_pad

    pref, asks, shifts, streams, entries = [], [], [], [], []
    token = engine.encode(" something")
    assert len(token) == 1
    for i, (slug, scene) in examples:
        names = NAMES[2 * i : 2 * i + 2]
        stream = 505_000_000 + i
        streams.append(torch.Generator(device="cuda").manual_seed(stream))
        for order in (0, 1):
            for target in (0, 1):
                slot = order ^ target
                for arm in ARMS:
                    notes, request = prompts(scene, names, order, target, arm)
                    head, tail = chat(engine.tok, notes + "SLATE").split("SLATE")
                    ids, ask = engine.encode(head), engine.encode(request + tail)
                    assert ids + ask == engine.encode(chat(engine.tok, notes + request))
                    pos = [j - len(ids) for j, t in enumerate(ids) if t == token[0]]
                    assert len(pos) == (1 if arm.startswith("visible") else 2)
                    pref.append(ids)
                    asks.append(ask)
                    shifts.append(
                        pos[slot ^ int(arm.endswith("_other"))]
                        if arm.startswith("strong")
                        else None
                    )
                    entries.append(
                        dict(
                            id=slug,
                            scene=scene,
                            prompt=notes + request,
                            condition=arm,
                            stream=stream,
                            model=info("q4")["model"],
                            order=order,
                            target=target,
                            slot=slot,
                            writer=names[target],
                            people=names,
                        )
                    )
    x, mask = left_pad(pref, engine.tok.eos_token_id)
    edits = joy.new_zeros((*x.shape, len(joy)))
    for i, p in enumerate(shifts):
        if p is not None:
            edits[i, p] = 1.25 * joy

    def hook(module, args, h):
        return modified(h, edits)

    with engine.model.model.layers[layer].register_forward_hook(hook):
        cache = engine.model.model(
            input_ids=x,
            attention_mask=mask,
            position_ids=(mask.cumsum(-1) - 1).clamp_min(0),
            use_cache=True,
        ).past_key_values
    ids, qmask = left_pad(asks, engine.tok.eos_token_id)
    mask = torch.cat((mask, qmask), dim=1)
    stop = engine.model.generation_config.eos_token_id
    stop = {engine.tok.eos_token_id} | set(stop if isinstance(stop, list) else [stop])
    generated = []
    for _ in range(LIMIT):
        pos = (mask.cumsum(-1) - 1)[:, -ids.size(1) :]
        out = engine.model.model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=pos,
            past_key_values=cache,
            use_cache=True,
        )
        logits = out.last_hidden_state[:, -1].float() @ engine.out.T
        ids = choose_tokens(logits, streams)
        generated.append(ids)
        mask = torch.cat((mask, torch.ones_like(ids)), dim=1)
    for entry, tokens in zip(entries, torch.cat(generated, dim=1).cpu().tolist()):
        end = next((i for i, t in enumerate(tokens) if t in stop), None)
        token_ids = tokens[:end]
        story = engine.tok.decode(
            token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        yield dict(
            **entry,
            text=story,
            tokens=len(token_ids),
            truncated=end is None,
            repeated=repeated(story),
            words=len(WORD.findall(story)),
            stop_id=None if end is None else tokens[end],
            token_ids=token_ids,
        )


def write(output):
    from experiment import Reader, emit, info, save
    from gallery import LIMIT, TEMPERATURE, TOP_K, TOP_P
    from slots import train

    output.mkdir(exist_ok=True, parents=True)
    engine = Reader("q4")
    layer = engine.blocks[0]
    local, stats = train(engine, "")
    save(
        output / "fresh_meta.json",
        dict(
            **info("q4"),
            block=layer,
            ratio=1.25,
            arms=ARMS,
            directions=stats,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            top_k=TOP_K,
            limit=LIMIT,
            batch=SIZE,
        ),
    )
    examples = list(enumerate(SCENES.items()))
    with (output / "fresh.jsonl").open("w", encoding="utf8", newline="\n") as handle:
        for j in range(0, len(examples), SIZE):
            for row in generate(engine, examples[j : j + SIZE], layer, local[layer][0]):
                emit(handle, row)
            handle.flush()
            print("subjects", j + SIZE, flush=True)


def rate(output):
    import torch
    from experiment import chat, emit, info, load, padded, save

    stories = [
        json.loads(line)
        for line in (output / "fresh.jsonl").read_text(encoding="utf8").splitlines()
    ]
    model, tok = load("olmo")
    save(output / "fresh_ratings_meta.json", dict(**info("olmo"), joy=PROMPTS["joy"], terms=TERMS))
    dec = model.lm_head.weight.float()
    labels = [tok.encode(x, add_special_tokens=False) for x in ("A", "B")]
    assert all(len(ids) == 1 for ids in labels)
    pairs = [(r, task, order) for r in stories for task in ("joy", "masked") for order in (0, 1)]
    with (output / "fresh_ratings.jsonl").open("w", encoding="utf8", newline="\n") as out:
        for start in range(0, len(pairs), 48):
            batch = pairs[start : start + 48]
            seqs = []
            for r, task, order in batch:
                if task == "masked":
                    r = dict(r, text=redact(r["text"]))
                text = chat(tok, prompt(r, "joy", order))
                seqs.append(tok.encode(text, add_special_tokens=False))
            seq = padded(seqs, tok.eos_token_id)
            last = torch.tensor([len(s) - 1 for s in seqs], device="cuda")
            hs = model.model(input_ids=seq, use_cache=False).last_hidden_state
            logits = hs[torch.arange(len(batch), device="cuda"), last].float() @ dec.T
            ab = logits[:, [lab[0] for lab in labels]]
            mass = (ab.logsumexp(1) - logits.logsumexp(1)).exp()
            for (r, task, order), (a, b, p) in zip(
                batch, torch.cat((ab, mass[:, None]), 1).cpu().tolist()
            ):
                emit(
                    out,
                    dict(
                        id=r["id"],
                        target=r["target"],
                        note_order=r["order"],
                        condition=r["condition"],
                        task=task,
                        order=order,
                        logit_a=a,
                        logit_b=b,
                        ab_mass=p,
                    ),
                )
            print("ratings", start + len(batch), flush=True)


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--rate", action="store_true")
    args = parser.parse_args()
    with torch.inference_mode():
        (rate if args.rate else write)(args.output)
