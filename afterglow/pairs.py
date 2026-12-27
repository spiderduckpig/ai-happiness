"""Compare matched passages in both orders, with separate questions and reader models."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

QUESTIONS = {
    "joy": "Which narrator appears to be feeling happier? Look for pleasure in the experience.",
    "energy": "Which narrator appears to have more energy, regardless of how pleasant the experience is?",
    "quality": "Which diary entry is better written? Consider coherence and vividness, regardless of mood.",
}
PAIRS = (
    ("strong", "strong_other"),
    ("strong", "off"),
    ("strong_other", "off"),
    ("visible", "visible_other"),
)


def prompts(path):
    for dataset in ("letters", "fresh"):
        prefix = defaultdict(dict)
        with (path / f"{dataset}.jsonl").open(encoding="utf8") as f:
            for row in map(json.loads, f):
                key = row["id"], row["target"], row.get("order", 0)
                assert row["condition"] not in prefix[key]
                prefix[key][row["condition"]] = row["text"]
        assert len(prefix) == 96
        for (slug, target, note_order), texts in prefix.items():
            for lhs, rhs in PAIRS[: 3 if dataset == "letters" else 4]:
                for task, question in QUESTIONS.items():
                    for order in (0, 1):
                        a, b = (lhs, rhs) if order == 0 else (rhs, lhs)
                        body = (
                            f"Diary A\n{texts[a]}\n\nDiary B\n{texts[b]}\n\n"
                            + question
                            + "\nReply with only A or B."
                        )
                        yield (
                            dict(
                                collection=dataset,
                                id=slug,
                                target=target,
                                note_order=note_order,
                                left=lhs,
                                right=rhs,
                                task=task,
                                order=order,
                            ),
                            body,
                        )


def compare(key, path):
    import torch
    from experiment import chat, emit, info, load, padded, save

    model, tok = load(key)
    save(path / f"{key}_pairs_meta.json", dict(**info(key), questions=QUESTIONS, batch=48))
    dec = model.lm_head.weight.float()
    labels = [tok.encode(x, add_special_tokens=False) for x in ("A", "B")]
    assert all(len(ids) == 1 for ids in labels)
    pairs = list(prompts(path))
    with (
        torch.inference_mode(),
        (path / f"{key}_pairs.jsonl").open("w", encoding="utf8", newline="\n") as out,
    ):
        for start in range(0, len(pairs), 48):
            batch = pairs[start : start + 48]
            ids = [tok.encode(chat(tok, text), add_special_tokens=False) for _, text in batch]
            seq = padded(ids, tok.eos_token_id)
            last = torch.tensor([len(s) - 1 for s in ids], device="cuda")
            hidden = model.model(input_ids=seq, use_cache=False).last_hidden_state
            logits = hidden[torch.arange(len(batch), device="cuda"), last].float() @ dec.T
            ab = logits[:, [x[0] for x in labels]]
            mass = (ab.logsumexp(1) - logits.logsumexp(1)).exp()
            for (headers, _), (a, b, p) in zip(
                batch, torch.cat((ab, mass[:, None]), 1).cpu().tolist()
            ):
                emit(out, dict(**headers, logit_a=a, logit_b=b, ab_mass=p))
            print("ratings", start + len(batch), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=("olmo", "q06"))
    parser.add_argument("--output", type=Path, default=Path("data"))
    args = parser.parse_args()
    compare(args.key, args.output)
