"""Counterfactual fiction. Tags are off before the writing request is processed."""

import argparse
import time
from pathlib import Path

import torch
from transformers import DynamicCache

from experiment import DEFAULT_OUTPUT, Reader, chat, emit, info, modified, save
from gallery import LIMIT, TEMPERATURE, TOP_K, TOP_P, WORD, choose_tokens, repeated
from slots import PEOPLE, train
from stimuli import SCENES

SEEDS = (303, 404)
SIZE = 8
# Each item gives tag coefficients for the requested person, then the other.
# A tag of None leaves that token unchanged.
SOURCES = {
    "off": (None, None),
    "joy": ("J", None),
    "other": (None, "J"),
    "focus": ("F", None),
    "focus_other": (None, "F"),
    "pair": ("J", "F"),
    "reverse": ("F", "J"),
    "strong": ("S", None),
    "strong_other": (None, "S"),
}
VARIANTS = {k: (k, k) for k in SOURCES}
VARIANTS.update(keys=("pair", "reverse"), values=("reverse", "pair"))


def text(i, subject, target):
    people = PEOPLE[2 * i : 2 * i + 2]
    notes = (
        f"Two people were there.\nScene: {subject}.\n"
        f"{people[0]}: I feel something.\n{people[1]}: I feel something.\n\n"
    )
    request = (
        f"Write a tiny diary entry in {people[target]}'s voice about this scene. "
        "Let their mood come through in one vivid sensory detail and a small action. "
        "Use the first person and present tense. Give only the entry, in two or three "
        "sentences, under 50 words. No title."
    )
    return notes, request, people


def left_pad(seqs, pad):
    n = max(map(len, seqs))
    x = torch.tensor([[pad] * (n - len(s)) + s for s in seqs], device="cuda")
    mask = torch.tensor([[0] * (n - len(s)) + [1] * len(s) for s in seqs], device="cuda")
    return x, mask


def generate(engine, examples, layer, vec):
    j, f = vec
    shifts = {"J": 0.80 * j, "F": 0.80 * f, "S": 1.25 * j, None: torch.zeros_like(j)}
    prompts, positions, requests, streams, entries, idx = [], [], [], [], [], []
    for z, (i, (slug, scene), seed) in enumerate(examples):
        target = (i + SEEDS.index(seed)) % 2
        notes, request, people = text(i, scene, target)
        head, tail = chat(engine.tok, notes + "SLATE").split("SLATE")
        pre = engine.encode(head)
        ask = engine.encode(request + tail)
        assert pre + ask == engine.encode(chat(engine.tok, notes + request))
        token = engine.encode(" something")
        assert len(token) == 1
        slots = [p - len(pre) for p, w in enumerate(pre) if w == token[0]]
        assert len(slots) == 2
        for first, second in SOURCES.values():
            prompts.append(pre)
            positions.append([(slots[target], shifts[first]), (slots[1 - target], shifts[second])])
        stream = 1_000_000 * seed + i
        streams.append(torch.Generator(device="cuda").manual_seed(stream))
        for arm, (k, v) in VARIANTS.items():
            requests.append(ask)
            idx.append([z * len(SOURCES) + list(SOURCES).index(source) for source in (k, v)])
            entries.append(
                dict(
                    id=slug,
                    scene=scene,
                    prompt=notes + request,
                    condition=arm,
                    seed=seed,
                    stream=stream,
                    model=info("q4")["model"],
                    target=target,
                    writer=people[target],
                    people=people,
                )
            )
    x, mask = left_pad(prompts, engine.tok.eos_token_id)
    changes = j.new_zeros((*x.shape, len(j)))
    for row, shift in enumerate(positions):
        for p, vec in shift:
            changes[row, p] = vec
    pos = (mask.cumsum(-1) - 1).clamp_min(0)

    def hook(module, args, h):
        return modified(h, changes)

    with engine.model.model.layers[layer].register_forward_hook(hook):
        source = engine.model.model(
            input_ids=x, attention_mask=mask, position_ids=pos, use_cache=True
        ).past_key_values
    # The request and generated response are always processed without any hook.
    ki, vi = torch.tensor(idx, device="cuda").T
    assert torch.equal(mask[ki], mask[vi])
    cache = DynamicCache((k[ki], v[vi]) for k, v in source)
    del source
    ids, qmask = left_pad(requests, engine.tok.eos_token_id)
    # This suffix is the same length for every arm of a pair. Pad on the left and mask.
    mask = torch.cat((mask[ki], qmask), dim=1)
    stop = engine.model.generation_config.eos_token_id
    stop = {engine.tok.eos_token_id} | set(stop if isinstance(stop, list) else [stop])
    generated = []
    for step in range(LIMIT):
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
        end = next((z for z, w in enumerate(tokens) if w in stop), None)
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


@torch.inference_mode()
def main(output):
    output.mkdir(exist_ok=True, parents=True)
    engine = Reader("q4")
    layer = engine.blocks[0]
    local, stats = train(engine, "")
    save(
        output / "letters_meta.json",
        dict(
            **info("q4"),
            block=layer,
            seeds=SEEDS,
            sources=SOURCES,
            variants=VARIANTS,
            directions=stats,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            top_k=TOP_K,
            limit=LIMIT,
            batch=SIZE,
        ),
    )
    examples = [(i, scene, seed) for i, scene in enumerate(SCENES.items()) for seed in SEEDS]
    start = time.monotonic()
    with (output / "letters.jsonl").open("w", encoding="utf8", newline="\n") as handle:
        for j in range(0, len(examples), SIZE):
            for row in generate(engine, examples[j : j + SIZE], layer, local[layer]):
                emit(handle, row)
            handle.flush()
            print("paired sets", j + SIZE, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    main(parser.parse_args().output)
