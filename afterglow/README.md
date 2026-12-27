# Afterglow

[![Two identical notes. One hidden difference.](reader/cover.svg)](https://github.com/spiderduckpig/ai-happiness/releases/tag/afterglow-v1)

**[Download the interactive book](https://github.com/spiderduckpig/ai-happiness/releases/download/afterglow-v1/Afterglow.html)** · [Read the selection on GitHub](SCENES.md) · [Study](METHODS.md) · [Further checks](CHECKS.md)

Save the HTML file, then open it in a browser. All the text and data it uses are in the file. No service receives your choices.

## Where to start

1. Read **Paper boats** and **The echo**. Both use the explicit request for pure happiness. Switch to *Plain request* to see the same subject and random stream without either intervention.
2. Open **Blind pairs**. Each pair comes from the same request for an entry in one writer’s voice. Can you tell which writer received a hidden positive cue? The book reveals the intervention after your choice.
3. Open **Experiment**. Give the altered memory to the tokens for names, state words or surrounding text. Each point comes from saved responses. The controls never run a model on your device.

## What changed

In the fresh writing comparison, moving the cue to the requested writer raised an independent model’s mean happiness score from .455 to .619. The difference was positive on 23 of 24 subjects. The exception was *A slice of cake*. Prompting with a visible word worked even better. A weaker cue in the earlier experiment depended strongly on which writer came first.

A separate test asked what happens when the keys and values of a model’s memory disagree. Allowing state words to read this memory favored the key source more than allowing names to read it. The [ordering survived](CHECKS.md) when we restored access for the surrounding words, for every scene in three models and two question formats. It can disappear on hard choices. The study concerns language and retrieval. It does not establish that a model experiences an emotion.

## Inside the collection

- [1,056 paired diary entries](data/letters.jsonl) and [480 entries on new subjects](data/fresh.jsonl)
- [480 short scenes comparing steering with explicit prompting](data/gallery.jsonl)
- [Original memory tests](data/contrasts.csv) and [tests of how the cache is read](data/lookup.csv)

From this directory, run `uv run --frozen python verify.py --recompute` to check the archive and reproduce its tables without a GPU. Run `uv run --frozen python replay.py --dry-run` to inspect the inference commands.

The archive has 2,016 generation records and 1,887 distinct text strings. Every record is retained. To rebuild the book and the 72-piece selection, run `uv run --frozen python build_reader.py`.
