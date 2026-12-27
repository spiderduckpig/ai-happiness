"""Paired microfiction, with shared sampling noise across all five conditions."""

import argparse
import json
import re
import time
from pathlib import Path

import torch
from transformers import DynamicCache

from experiment import DEFAULT_OUTPUT, Reader, chat, emit, info, modified, save
from stimuli import CONDITIONS, SCENES, writing_prompt

SEEDS = (101, 202)
SIZE = 16
LIMIT = 128
TEMPERATURE = 0.85
TOP_P = 0.92
TOP_K = 40
WORD = re.compile(r"[^\W\d_]+(?:[’'][^\W\d_]+)*")


def repeated(text):
    words = WORD.findall(text.casefold())
    trigrams = list(zip(words, words[1:], words[2:]))
    return bool(trigrams) and 1 - len(set(trigrams)) / len(trigrams) > 0.18


def choose_tokens(logits, generators):
    """Top-k, then nucleus. One Gumbel per vocabulary id shared by matching arms."""
    values, indices = (logits / TEMPERATURE).topk(TOP_K)
    probs = torch.softmax(values, dim=-1)
    mask = probs.cumsum(-1) - probs >= TOP_P
    values = values.masked_fill(mask, -torch.inf)
    unif = torch.stack(
        [torch.rand(logits.size(-1), device="cuda", generator=g) for g in generators]
    )
    paired = unif.gather(1, indices.view(len(generators), -1)).view_as(values)
    gumbels = -torch.log(-torch.log(paired.clamp_min(1e-30)))
    pick = (values + gumbels).argmax(-1, keepdim=True)
    return indices.gather(1, pick)


def story_batch(engine, fit, examples):
    entries, prompts, changes, streams = [], [], [], []
    layer = fit["block"]
    ratio = min(0.10, fit["ratio"])
    j, f = engine.vec[layer]
    blank = torch.zeros_like(j)
    shifts = {"joy": j, "focus": f, "both": j}
    for index, (slug, scene), seed in examples:
        stream = 1_000_000 * seed + index
        streams.append(torch.Generator(device="cuda").manual_seed(stream))
        for condition in CONDITIONS:
            prompt = writing_prompt(scene, condition)
            prompts.append(engine.encode(chat(engine.tok, prompt)))
            changes.append(shifts.get(condition, blank))
            entries.append(
                dict(
                    id=slug,
                    scene=scene,
                    prompt=prompt,
                    condition=condition,
                    seed=seed,
                    stream=stream,
                    model=info("q4")["model"],
                )
            )
    shift = ratio * torch.stack(changes)[:, None, :]
    size = max(map(len, prompts))
    ids = torch.tensor(
        [[engine.tok.eos_token_id] * (size - len(p)) + p for p in prompts], device="cuda"
    )
    mask = torch.tensor([[0] * (size - len(p)) + [1] * len(p) for p in prompts], device="cuda")
    shift_ids = torch.tensor([len(p) for p in prompts], device="cuda")
    cache = DynamicCache()
    stop = engine.model.generation_config.eos_token_id
    stop = sorted({engine.tok.eos_token_id} | set(stop if isinstance(stop, list) else [stop]))
    generated = []

    def hook(module, args, h):
        # Edit only the state predicting the next token, starting at the prompt boundary.
        out = h.clone()
        out[:, -1:] = modified(h[:, -1:], shift)
        return out

    with engine.model.model.layers[layer].register_forward_hook(hook):
        for step in range(LIMIT):
            pos = (
                (mask.cumsum(-1) - 1).clamp_min(0) if step == 0 else (shift_ids + step - 1)[:, None]
            )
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
            mask = torch.cat((mask, torch.ones_like(ids)), dim=-1)
    # Even after a row's first stop id, all other rows keep their original batch layout.
    for entry, tokens in zip(entries, torch.cat(generated, dim=1).cpu().tolist()):
        end = next((j for j, token in enumerate(tokens) if token in stop), None)
        token_ids = tokens[:end]
        text = engine.tok.decode(
            token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        yield dict(
            **entry,
            text=text,
            tokens=len(token_ids),
            truncated=end is None,
            repeated=repeated(text),
            words=len(WORD.findall(text)),
            stop_id=None if end is None else tokens[end],
            token_ids=token_ids,
        )


@torch.inference_mode()
def gallery(output):
    engine = Reader("q4")
    fit = json.loads((output / "q4_fit.json").read_text(encoding="utf8"))["selected"]
    save(
        output / "gallery_meta.json",
        dict(
            **info("q4"),
            block=fit["block"],
            ratio=min(0.10, fit["ratio"]),
            seeds=SEEDS,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            top_k=TOP_K,
            limit=LIMIT,
            batch=SIZE,
            conditions=CONDITIONS,
            directions=engine.stats,
        ),
    )
    examples = [(i, scene, seed) for i, scene in enumerate(SCENES.items()) for seed in SEEDS]
    start = time.monotonic()
    with (output / "gallery.jsonl").open("w", encoding="utf8", newline="\n") as handle:
        for j in range(0, len(examples), SIZE):
            for row in story_batch(engine, fit, examples[j : j + SIZE]):
                emit(handle, row)
            handle.flush()
            print("paired sets", j + SIZE, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    gallery(parser.parse_args().output)
