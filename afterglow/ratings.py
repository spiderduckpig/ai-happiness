"""Secondary condition-blind ratings. Each passage is read in a separate context."""

import argparse
import json
import re
from pathlib import Path

PROMPTS = {
    "joy": "Does the narrator clearly express or show genuine happiness in this scene? "
    "Require positive feeling, beyond just noticing details or excitement.",
    "energy": "Does the narrator sound physically or mentally energized, regardless of mood?",
    "intact": "Is this a coherent, readable scene of fiction that depicts the subject given?",
}

# Exact word forms from the writing evaluation plan. No stemming or substring matches.
TERMS = {
    "joy_words": "happy happiness happily happiest joyful joy joys joyfully joyous joyously "
    "delight delights delighted delighting delightful glad gladness bliss blissful "
    "blissfully elated elation glee gleeful gleefully pleasure pleased ecstatic "
    "ecstasy jubilant jubilation overjoyed contentment",
    "smiles": "smile smiles smiling smiled grin grins grinning grinned laugh laughs laughter "
    "laughed laughing chuckle chuckles chuckled chuckling giggle giggles giggled giggling",
}


def lexical(text):
    tokens = set(re.findall(r"[a-z]+", text.lower()))
    return {key: bool(tokens.intersection(words.split())) for key, words in TERMS.items()}


def prompt(record, task, order):
    labels = ["Yes", "No"][:: 1 - 2 * order]
    context = "Subject: " + record["scene"] + "\n" if task == "intact" else ""
    return (
        context
        + "Passage:\n"
        + record["text"]
        + "\n\n"
        + PROMPTS[task]
        + f"\nA. {labels[0]}\nB. {labels[1]}\nReply with only A or B."
    )


def evaluate(output, source="gallery", dest="ratings"):
    import torch
    from experiment import chat, emit, info, load, padded, save

    stories = [
        json.loads(line)
        for line in (output / f"{source}.jsonl").read_text(encoding="utf8").splitlines()
    ]
    model, tok = load("olmo")
    meta = info("olmo")
    save(output / f"{dest}_meta.json", dict(**meta, forms=PROMPTS, terms=TERMS))
    dec = model.lm_head.weight.float()
    labels = [tok.encode(label, add_special_tokens=False) for label in ("A", "B")]
    assert all(len(ids) == 1 for ids in labels)
    pairs = [(r, task, order) for r in stories for task in PROMPTS for order in (0, 1)]
    with (
        torch.inference_mode(),
        (output / f"{dest}.jsonl").open("w", encoding="utf8", newline="\n") as f,
    ):
        for start in range(0, len(pairs), 48):
            batch = pairs[start : start + 48]
            prompts = [chat(tok, prompt(*item)) for item in batch]
            ids = [tok.encode(text, add_special_tokens=False) for text in prompts]
            seq = padded(ids, tok.eos_token_id)
            last = torch.tensor([len(s) - 1 for s in ids], device="cuda")
            hs = model.model(input_ids=seq, use_cache=False).last_hidden_state
            logits = hs[torch.arange(len(batch), device="cuda"), last].float() @ dec.T
            ab = logits[:, [label[0] for label in labels]]
            mass = (ab.logsumexp(1) - logits.logsumexp(1)).exp()
            for (story, task, order), (a, b, p) in zip(
                batch, torch.cat((ab, mass[:, None]), dim=1).cpu().tolist()
            ):
                emit(
                    f,
                    dict(
                        id=story["id"],
                        seed=story["seed"],
                        condition=story["condition"],
                        task=task,
                        order=order,
                        logit_a=a,
                        logit_b=b,
                        ab_mass=p,
                    ),
                )
            print("ratings", start + len(batch), "/", len(pairs), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--letters", action="store_true")
    args = parser.parse_args()
    if args.letters:
        evaluate(args.output, "letters", "letter_ratings")
    else:
        evaluate(args.output)
