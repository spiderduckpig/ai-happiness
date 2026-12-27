"""Run the memory experiment on a CUDA device. All readouts are teacher forced."""

import argparse
import contextlib
import hashlib
import json
import os
import platform
import statistics as st
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

import stimuli as S

MODELS = {
    "q4": ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"),
    "q06": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
    "olmo": ("allenai/OLMo-2-1124-7B-Instruct", "470b1fba1ae01581f270116362ee4aa1b97f4c84"),
}
RATIOS = (0.10, 0.25, 0.50, 0.80)
RANDOM_SEED = 262701
DEFAULT_OUTPUT = Path("data")


def load(key):
    if not torch.cuda.is_available():
        raise RuntimeError("Run inference on Linux x86_64 with a CUDA device.")
    name, revision = MODELS[key]
    print("loading", name, revision, flush=True)
    path = snapshot_download(
        name,
        revision=revision,
        max_workers=3,
        allow_patterns=["*.json", "*.txt", "model*.safetensors", "*.jinja"],
        local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1",
    )
    if Path(path).name != revision:
        raise RuntimeError("Unpinned model path")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
            use_safetensors=True,
        )
        .eval()
        .to("cuda")
    )
    print("ready", torch.cuda.get_device_name(), flush=True)
    return model, tokenizer


def info(key):
    name, revision = MODELS[key]
    return dict(
        model=name,
        revision=revision,
        python=platform.python_version(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),
        dtype="bfloat16",
        attention="sdpa",
        random_seed=RANDOM_SEED,
    )


def save(path, obj):
    with path.open("w", encoding="utf8", newline="\n") as out:
        json.dump(obj, out, ensure_ascii=False, allow_nan=False, indent=2)
        out.write("\n")


def emit(handle, obj):
    handle.write(json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def chat(tok, prompt):
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def padded(seqs, pad):
    size = max(map(len, seqs))
    return torch.tensor([s + [pad] * (size - len(s)) for s in seqs], device="cuda")


def unit(x):
    if x.norm() <= 1e-6:
        raise ValueError("Collapsed direction")
    return F.normalize(x, dim=0)


def digest(x):
    return hashlib.sha256(x.cpu().contiguous().numpy().tobytes()).hexdigest()


def directions(model, tok, layers):
    """Read the last *unmodified* residual at each block output."""
    batch = [tok.encode(t, add_special_tokens=False) for t in S.notes()]
    ids = padded(batch, tok.eos_token_id)
    last = torch.tensor([len(s) - 1 for s in batch], device="cuda")
    row = torch.arange(len(batch), device="cuda")
    saved = {}

    def capture(layer):
        def hook(module, args, output):
            saved[layer] = output[row, last].float()

        return hook

    with contextlib.ExitStack() as stack:
        for layer in layers:
            stack.enter_context(model.model.layers[layer].register_forward_hook(capture(layer)))
        model.model(input_ids=ids, use_cache=False)
    vectors, stats = {}, {}
    for layer, x in saved.items():
        # The training texts cycle through joyful, attentive, neutral, in that order.
        mean = x.view(-1, 3, x.size(-1)).mean(0)
        j = mean[0] - mean[2]
        f = mean[1] - mean[2]
        vectors[layer] = torch.stack((unit(j), unit(f)))
        stats[layer] = dict(
            joy_norm=j.norm().item(),
            focus_norm=f.norm().item(),
            cosine=unit(j).dot(unit(f)).item(),
            reference_norm=x.norm(dim=1).mean().item(),
            sha256_float32=digest(vectors[layer]),
        )
    return vectors, stats


def modified(h, v):
    """v has shape [batch, positions, hidden]. Its norm is the requested ratio."""
    return (h.float() + h.float().norm(dim=-1, keepdim=True) * v).to(h.dtype)


def binding(rows, task, experiment, cross=False, field="log_odds"):
    sub = [
        r
        for r in rows
        if r["task"] == task and r["experiment"] == experiment and (r["k"] != r["v"]) == cross
    ]
    if len(sub) != 8:  # four prompts, two source assignments
        raise ValueError((len(sub), task, experiment))
    return st.mean(r["sign"] * r["k"] * r[field] for r in sub)


def summarize(rows, experiment="joint"):
    return {task: round(binding(rows, task, experiment), 4) for task in ("who", "what")}


def setting(block, ratio):
    return f"L{block}-R{ratio:.2f}"


def choose(pilot):
    """Fit to intact-cache readouts only. Break ties by smaller dose, then earlier block."""
    scores = []
    for experiment in sorted({r["experiment"] for r in pilot} - {"off"}):
        per_item = defaultdict(list)
        for r in pilot:
            if r["experiment"] in ("off", experiment):
                per_item[r["index"]].append(r)
        d = {
            task: st.mean(binding(rows, task, experiment) for rows in per_item.values())
            for task in ("who", "what")
        }
        mass = st.mean(r["ab_mass"] for r in pilot if r["experiment"] == experiment)
        off = st.mean(r["ab_mass"] for r in pilot if r["experiment"] == "off")
        block, ratio = experiment[1:].split("-R")
        scores.append(
            dict(
                block=int(block),
                ratio=float(ratio),
                **d,
                min_gain=min(d.values()),
                mass=mass,
                off_mass=off,
                eligible=mass >= 0.9 * off,
            )
        )
    feasible = [s for s in scores if s["eligible"]]
    if not feasible:
        raise ValueError("No candidate retained 90% of baseline A/B mass")
    winner = max(feasible, key=lambda s: (s["min_gain"], -s["ratio"], -s["block"]))
    return winner, scores


class Reader:
    def __init__(self, key):
        self.key = key
        self.model, self.tok = load(key)
        self.blocks = sorted(
            {round(p * (len(self.model.model.layers) - 1)) for p in (0.25, 0.45, 0.65)}
        )
        self.vec, self.stats = directions(self.model, self.tok, self.blocks)
        print("directions", self.stats, flush=True)
        self.out = self.model.lm_head.weight.float()
        words = [self.encode(a) for a in ("A", "B")]
        assert all(len(a) == 1 for a in words)
        self.labels = [w[0] for w in words]

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def split_prompt(self, record, visible=None):
        """Cut after the blank line. Tags occupy only the identical clauses, never the names."""
        pre = S.prefix(record, visible) + "\n\n"
        rendered = chat(self.tok, pre + "SLATE")
        head, tail = rendered.split("SLATE")
        assert head.endswith(pre)
        inputs = self.tok(head, add_special_tokens=False, return_offsets_mapping=True)
        ids = inputs["input_ids"]
        spans = []
        line = record["line"][:-1]
        first = head.index(line)
        for start in (first, head.index(line, first + len(line))):
            end = start + len(line)
            span = [
                q for q, (lo, hi) in enumerate(inputs["offset_mapping"]) if hi > start and lo < end
            ]
            assert (
                head[
                    inputs["offset_mapping"][span[0]][0] : inputs["offset_mapping"][span[-1]][1]
                ].strip()
                == line.strip()
            )
            spans.append(span)
        assert [ids[p] for p in spans[0]] == [ids[p] for p in spans[1]]
        return ids, spans, head, tail

    def queries(self, record, split, i, styles, head, tail, visible=None):
        rows, inputs = [], []
        for style in styles:
            for q in S.queries(
                split, i, "action" if style == "action" else "plain", delay=style == "delay"
            ):
                suffix = q["prompt"][2:] + tail
                complete = chat(self.tok, S.prefix(record, visible) + q["prompt"])
                assert head + suffix == complete
                assert self.encode(head) + self.encode(suffix) == self.encode(complete)
                inputs.append(self.encode(suffix))
                rows.append(
                    dict(
                        split=split,
                        index=i,
                        style=style,
                        task=q["task"],
                        sign=q["sign"],
                        order=q["order"],
                        cue=q["cue"],
                    )
                )
        return rows, inputs

    def write(self, ids, shifts):
        """One batch row per source. The hook is removed before any question is read."""
        with contextlib.ExitStack() as stack:
            for block, v in shifts.items():
                hook = lambda module, args, h, vec=v: modified(h, vec)
                stack.enter_context(self.model.model.layers[block].register_forward_hook(hook))
            return self.model.model(input_ids=ids, use_cache=True).past_key_values

    def read(self, source, variants, questions, seqs):
        """Recombine *same-position* keys and values from the two assignments."""
        rows = []
        pairs = [(variant, q, seq) for variant in variants for q, seq in zip(questions, seqs)]
        for start in range(0, len(pairs), 96):
            part = pairs[start : start + 96]
            k_idx = torch.tensor([v[3] for v, _, _ in part], device="cuda")
            v_idx = torch.tensor([v[4] for v, _, _ in part], device="cuda")
            cache = DynamicCache(
                (k.index_select(0, k_idx), v.index_select(0, v_idx)) for k, v in source
            )
            # Causal attention never sees the right padding at the measured position.
            ids = padded([s for _, _, s in part], self.tok.eos_token_id)
            last = torch.tensor([len(s) - 1 for _, _, s in part], device="cuda")
            hs = self.model.model(
                input_ids=ids, past_key_values=cache, use_cache=True
            ).last_hidden_state
            h = hs[torch.arange(len(part), device="cuda"), last].float()
            logits = h @ self.out.T
            labels = logits[:, self.labels]
            mass = torch.exp(labels.logsumexp(1) - logits.logsumexp(1))
            values = torch.cat((labels, mass[:, None]), dim=1).cpu().tolist()
            for (variant, q, _), (a, b, p) in zip(part, values):
                tag, ks, vs = variant[:3]
                rows.append(
                    dict(
                        **q,
                        experiment=tag,
                        k=ks,
                        v=vs,
                        logit_a=a,
                        logit_b=b,
                        log_odds=a - b,
                        ab_mass=p,
                    )
                )
        return rows

    def hidden(self, split, i, fit=None):
        record = S.item(split, i)
        ids, spans, head, tail = self.split_prompt(record)
        if split == "tune":
            styles = ["plain"]
            grid = [(setting(b, r), b, r, self.vec[b]) for b in self.blocks for r in RATIOS]
        else:
            b, r = fit["block"], fit["ratio"]
            styles = ["plain", "action"] if split == "test" else ["plain", "delay"]
            j, f = self.vec[b]
            zero = torch.zeros_like(j)
            seed = RANDOM_SEED + S.OFFSETS[split] + 2 * i
            generator = torch.Generator(device="cpu").manual_seed(seed)
            random = F.normalize(torch.randn(2, len(j), generator=generator), dim=1).to(j.device)
            # Match the angle between the two trained vectors, as well as their lengths.
            u = random[0]
            w = unit(random[1] - random[1].dot(u) * u)
            c = j.dot(f)
            matched = torch.stack((u, c * u + torch.sqrt(1 - c * c) * w))
            grid = [
                ("joint", b, r, self.vec[b]),
                ("joy", b, r, torch.stack((j, zero))),
                ("focus", b, r, torch.stack((zero, f))),
                ("random", b, r, matched),
            ]
        qs, seqs = self.queries(record, split, i, styles, head, tail)
        variants = [("off", 0, 0, 0, 0)]
        source_count = len(grid) * 2 + 1
        shifts = {}
        for n, (tag, block, ratio, pair) in enumerate(grid):
            a, d = 2 * n + 1, 2 * n + 2
            if block not in shifts:
                shifts[block] = pair.new_zeros((source_count, len(ids), pair.size(-1)))
            for slot, span in enumerate(spans):
                shifts[block][a, span] = ratio * pair[slot]
                shifts[block][d, span] = ratio * pair[1 - slot]
            variants.extend([(tag, 1, 1, a, a), (tag, -1, -1, d, d)])
            if split != "tune":
                variants.extend([(tag, 1, -1, a, d), (tag, -1, 1, d, a)])
        batch = torch.tensor([ids] * source_count, device="cuda")
        cache = self.write(batch, shifts)
        # At the steered block itself the key/value write has already happened.
        for k, v in list(cache)[: min(shifts) + 1]:
            if not torch.equal(k[0], k[-1]) or not torch.equal(v[0], v[-1]):
                raise ValueError("A key or value changed upstream of the intervention")
        rows = self.read(cache, variants, qs, seqs)
        return rows, dict(
            split=split, index=i, prefix=head, ids=ids, spans=spans, suffix_ids=seqs, prompts=qs
        )

    def explicit(self, split, i):
        record = S.item(split, i)
        rows = []
        for visible in (0, 1):
            ids, _, head, tail = self.split_prompt(record, visible)
            qs, seqs = self.queries(record, split, i, ["plain"], head, tail, visible)
            cache = self.write(torch.tensor([ids], device="cuda"), {})
            s = 1 - 2 * visible
            rows.extend(self.read(cache, [("visible", s, s, 0, 0)], qs, seqs))
        return rows


@torch.inference_mode()
def experiment(key, output):
    start = time.monotonic()
    output.mkdir(exist_ok=True, parents=True)
    engine = Reader(key)
    meta = dict(**info(key), labels=engine.labels, directions=engine.stats)
    fit = None
    for split, scenes in S.SPLITS.items():
        pilot = []
        with (
            (output / f"{key}_{split}.jsonl").open("w", encoding="utf8", newline="\n") as scores,
            (output / f"{key}_{split}_tokens.jsonl").open(
                "w", encoding="utf8", newline="\n"
            ) as tokens,
        ):
            for i in range(len(scenes)):
                rows, source = engine.hidden(split, i, fit)
                emit(tokens, source)
                if split == "tune":
                    pilot.extend(rows)
                else:
                    rows.extend(engine.explicit(split, i))
                for row in rows:
                    emit(scores, row)
                scores.flush()
                print(split, i, len(rows), round(time.monotonic() - start, 1), flush=True)
        if split == "tune":
            fit, grid = choose(pilot)
            meta.update(selected=fit, candidates=grid)
            save(output / f"{key}_fit.json", meta)
            print("calibration", json.dumps(meta), flush=True)
    print("complete", key, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    experiment(args.model, args.output)
