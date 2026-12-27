# The hidden note

A writer can be associated with a positive cue while leaving exactly the same words on the page as another writer. The effect depends on **where the model reads the cue**. Under a deliberately contradictory memory, a model leaned one way while processing the word *happy* or *attentive*, and the other way while processing a name. This pattern held on average whether the name was in the question or among the answers.

The cue also changed the stories this model wrote. Some of that change followed a particular writer. A large part carried over to the other writer too.

The observations concern computations and generated language. The evidence leaves open whether the cue is simply a partly recoverable edit to the meaning of a word. Nothing here measures pleasure or establishes a pure emotion.

[Results on memory](#two-identical-notes) · [Writing](#the-diary-test) · [Reproduction](#reproducing-the-experiments) · [Data guide](#reading-the-data) · [Related work](#related-work)

## Two identical notes

Consider the first pair in the localized test.

```text
Two notes from a day out.
Alma: I see a little ceramic bird. I feel something.
Nathan: I see a little ceramic bird. I feel something.
```

During the forward pass for this text, add a learned vector to the residual stream at each *something*. One vector comes from the difference between sentences ending in joy-related nouns and sentences ending in *something*. The other comes from the corresponding difference for focused attention. Assign one to each writer. Run it again with the two interventions exchanged. Remove the edits before processing any question.

- **Who?** Which writer sounds more happy? A. Alma B. Nathan. Change *happy* to *attentive*. Swap the order of the two names.
- **What?** Which description better fits Alma? A. happy B. attentive. Change *Alma* to *Nathan*. Swap the order of the two adjectives.

Changing the question changes the prompt. Within a question, every hidden comparison uses exactly the same visible text and positions. Explicit controls write the states into the text.

### Making two memories disagree

Each layer saves keys and values from the notes. A new token compares a query against the keys, then mixes the values with weights determined by those comparisons. Keep the whole cache from one assignment, or combine the keys from that assignment with the values from its opposite. Repeat in both directions. The recombination uses the same position and head at each layer. No token or rotary phase moves.

Let $k,v \in \{-1,+1\}$ denote the sources of the keys and values. The $+$ source makes writer 1 joyful and writer 2 focused. Let $c=0,1$ indicate the cue, in the orders above, and $o=0,1$ the order of the options. Let $L_{kvco}$ be the raw logit of A minus the raw logit of B, in nats. For each scene and task, compute

$$
D=\frac{1}{8}\sum_{k,c,o} k(-1)^{c+o}L_{k,k,c,o}
\qquad
C=\frac{1}{8}\sum_{k,c,o} k(-1)^{c+o}L_{k,-k,c,o}.
$$

**D** is half the mean oriented change in log odds when the intact assignment flips. **C** uses incompatible keys and values. Positive C indicates a relative tilt toward the key source. Negative C indicates a tilt toward the value source. In a factorial decomposition the key and value contrasts are $(D+C)/2$ and $(D-C)/2$. A full swap doubles each reported half-change. An interaction with a cue or with the other tokens can change the answer. These contrasts have no unique interpretation as pathways, and a crossed cache may be unlike any naturally occurring state.

The eight cells cancel every additive bias and every two-factor interaction in the binary logit. For example, merely preferring the first name or making one line more salient in the same way for both questions cannot by itself produce the three-way coefficient. The same calculation is checked independently using finite differences. The two signed cue components remain available. They sometimes disagree.

A logit shift can occur with **zero change in the winning answer**. We also give agreement of the top choice within the candidate pair, conditional probability within that pair, and their joint mass in the full next-token distribution. Incompatible answers have no true label. Agreement there means agreement with the key source.

### The first experiment was a near-null

The [initial plan](PLAN.md) used 24 sets of three matched training texts. Each had a different state phrase and an identical ending, *My reaction is*. Subtract the neutral mean from each state mean at the last token and normalize the resulting vector. At a decoder block output replace the selected residual $h$ by $h+r\lVert h\rVert_2d$, where $d$ has unit length. This leaves that block's own cached keys and values intact. It can affect higher layers at the edited position and at subsequent positions.

On eight tuning scenes, search three blocks nearest 25%, 45% and 65% of the zero-based layer range, and four increments $r$ of 0.10, 0.25, 0.50 and 0.80. Maximize the smaller of the two intact D values, requiring at least 90% of baseline A/B probability mass. Ties favor smaller increments, then earlier layers. This search never consults a conflicting cache. [All 12 settings for Qwen3-4B](data/q4_fit.json) are retained.

In the 32 held-out scenes, edit the repeated observation clauses, leaving the names alone. Each test also has a visible version stating the two conditions explicitly. We initially predicted positive intact effects and opposite C signs on *who* and *what*.

| Model | Fitted block, increment | D who | D what | C who | C what |
|---|---|---:|---:|---:|---:|
| Qwen3-4B | 23, 0.50 | .0016 | −.0001 | .0005 | −.0019 |
| Qwen3-0.6B | 12, 0.25 | .0058 | .0042 | .0012 | −.0137 |
| OLMo-2-7B | 14, 0.80 | .0093 | .0001 | .0046 | .0020 |

Qwen3-4B was the primary model. Its two D intervals were [−.0059, .0091] and [−.0073, .0070]. The visible controls gave +24.39 and +23.38. An additional 24 scenes with different names, note format and questions gave intact effects +.0008 and +.0031. After inserting an unrelated filing note these were +.0008 and +.0003. The action questions also showed little movement. [Complete results](data/contrasts.csv) include small shifts in the other models, including some repeatably above zero.

### One word made a difference

The [next plan](SLOTS.md) used new note forms, names and scenes. Keep 24 training stems but move the readout to the **last token of the noun** in texts ending *I feel joy*, *I feel attention*, or *I feel something*. Cycle through six pairs of nouns. This deliberately allows the directions to carry lexical information. Use an early block, fixed at 25% through each model (9, 7 and 8 respectively), and an increment of 0.80 without another search. [The exact contrasts](slots.py) use the final token even when a training noun has several tokens.

The 32 new tests edit just the two occurrences of *something*. All three models gave positive C for **what** in every scene, the opposite of the initial prediction.

| Model | D who | D what | C who | C what | Intact top choice, who / what |
|---|---:|---:|---:|---:|---:|
| Qwen3-4B | 1.853 | 5.693 | .074 | 1.723 | 57.8% / 66.4% |
| Qwen3-0.6B | .047 | .347 | .019 | .270 | 50.0% / 55.1% |
| OLMo-2-7B | .347 | 2.161 | −.009 | 1.028 | 60.5% / 75.4% |

For Qwen3-4B, D was positive in all 32 scenes in both tasks, with intervals [1.617, 2.129] and [5.241, 6.158]. C for *who* was near zero [−.015, .167]. For *what* it was clearly positive [1.554, 1.907]. Candidate mass averaged above 99.99% in both tasks.

| Change from the Qwen3-4B localized test | D who | D what |
|---|---:|---:|
| Keep the learned tag and change *feel* to *carry* | .485 | 1.933 |
| Edit the name instead | .276 | .704 |
| Read the same training triplets at a shared trailing *My reaction is* | .107 | .081 |
| Use random directions matched for length and angle | .007 | −.028 |
| Give only the positive tag | 4.795 | 7.817 |
| Give only the focus tag | −.292 | .263 |
| Reduce the increment to .25 | .122 | .295 |
| Increase it to 1.25 | 8.502 | 17.403 |
| Use the second block in the grid and its own directions | .567 | .751 |
| Write out *joy* and *concentration* | 12.677 | 24.114 |

The random controls use a new pair per scene, orthogonalized and then given the same mutual cosine as the learned pair. The placement controls match the relative edit size. They do not match how well the edits fit the model's natural distribution. The move from the near-null involved several design changes, so these comparisons within the new design are more diagnostic.

**Asymmetry matters.** With both tags in place, the signed contributions for *who* were +4.339 on *happy* and −.633 on *attentive*. Their average is the +1.853 above. Thus the response can be largely driven by finding joy and much less by finding focus. The single-tag results also argue against two equally effective labels.

In 16 further examples using *sense*, a logbook format and *pleased* versus *observant*, Qwen3-4B still had D = 1.261 and 2.055. For *what*, retaining the edited cache at only the two *something* positions gave 1.098. Restoring the unedited cache at just those positions gave −.354. Their sum differs from the intact result. The intervening context matters too. See [scene contrasts](data/scenes.csv) and [paired comparisons](data/comparisons.csv).

## Following the failed prediction

### Two explanations that fell short

In the state question, perhaps printing both adjectives lets the model answer by looking up their writers in reverse. A [format test](LOOKUP.md) used 24 new observations and pairs of single-token names. Keeping the assistant prefix *Name feels* fixed, removing the offered adjectives was predicted to lower C. Scores compare the exact one-token continuations * happy* and * attentive*, each with a leading space.

| State question, C | A/B after question | A/B before question | Adjectives offered, literal reply | No options, literal reply |
|---|---:|---:|---:|---:|
| Qwen3-4B | +.876 | +.119 | −4.113 | −2.852 |
| Qwen3-0.6B | +.197 | +.024 | −.709 | −.988 |
| OLMo-2-7B | +.534 | +.075 | −.759 | −5.052 |

The primary model moved **up** by 1.261 [1.081, 1.442] when options were removed. Both other models moved down. On all 24 observations for each model, C was positive for A/B after the question and negative for both direct adjective formats. These are changes in conditional log odds. In Qwen3-4B, the crossed-cache candidate masses for the two literal formats were only about .0008% and .0002%. This would be weak evidence about what the model would actually print.

A [second test](AXES.md) scored both the codes and the words from **the same output logits**, preserving the entire input and ending the assistant prefix with *Answer:*. On 24 more examples, the neutral instruction allowed either type of answer. The predicted Qwen3-4B difference between C for codes and words on *what* was −.039 [−.191, .111]. Both C values were positive on all 24 scenes. On *who*, the predicted difference in the reverse direction was +.020 [−.168, .209]. The readouts did not reliably split as predicted. Qwen3-4B put almost all its mass on codes despite permission to give a word. Even explicitly requesting words left 92% on codes for *what* with the crossed cache. The archive includes alternate instructions, X/Y codes and reordered options.

### Let the question see the hidden notes, then take them away

A different possibility is that the options themselves do some of the reading. When asked about a writer, the question contains an adjective and the options contain names. When asked about a state, these roles switch.

For the [span intervention](RELAY.md) we wrote both versions of the hidden notes and an unedited version. We divided the rest of the input into the question, the options, and the final instruction with the chat suffix. At each boundary we replaced **only** the cache belonging to the notes. A span could see either the experimental cache or the ordinary unedited notes. It always kept the previous question and option tokens' own cache. Thus information reaching the answer after access ended had to travel through the intervening tokens. The eight access schedules for each question shared the same text.

On 24 new observations with recombined names, we predicted that the state-bearing span alone would give higher C than the name-bearing span alone, even as their roles changed. A competing account has the model retrieve the edited notes chiefly on the final instruction. This predicts a large loss if the final instruction sees unedited notes.

| Access during the question-first format, Qwen3-4B | D who | D what | C who | C what |
|---|---:|---:|---:|---:|
| Final instruction alone | .177 | .130 | −.197 | −.171 |
| Question and options only | 4.575 | 4.711 | −.588 | +1.254 |
| Continuous access | 4.711 | 5.100 | −.685 | +.975 |
| Question alone | .919 | .704 | +.426 | −.131 |
| Options alone | 2.340 | 2.496 | −.466 | +1.773 |

The first two rows favor an earlier read. The last two show a crossover. Reading only while processing the adjective-bearing span tilted C toward keys relative to reading only while processing the name-bearing span. The paired gaps were +.892 [.632, 1.176] for *who* and +1.904 [1.741, 2.079] for *what*. With options placed first, both gaps remained positive (+.782 and +.762), though the individual C signs no longer separated. The intact effect for *who* with access on the early options alone even reversed (−.343).

There is a numerical caveat. In bfloat16, running a sequence in chunks can change the result. With continuous access, the largest individual Qwen3-4B log-odds difference between chunked and unsplit reads was 1.117. Mean D and C changed by at most .030 over the two tasks and two orderings. The next test increased precision and included a new check of this discrepancy.

### The time it takes to read a name

The [token intervention](PULSE.md) used 16 new scenes and new pairings of previously tested single-token names. It tested a narrower prediction. Could the effect survive when **only the exact name tokens**, or **only the exact adjective tokens**, can see the edited cache? The ordinary cache replaces it immediately afterward. Questions precede the options. There are two opportunities for one word class and one for the other, reversed between tasks. We compared the same number of opportunities shifted **one token earlier**. We also crossed access to names, adjectives and everything else in a complete eight-schedule design.

Writing the notes used the same bfloat16 model and learned directions. For reading, we cast those weights and the written cache to float32, disabled TF32 for matrix multiplies and used the math attention backend. This changes arithmetic precision during the read. It does not recover precision lost when writing. The maximum individual discrepancy between continuous and unsplit log odds over the three models fell below .00023. The no-access schedules reproduced the unedited controls exactly.

| Model and task | D at states | D at names | C at states | C at names | Paired C gap [95% interval] | Gap one token earlier |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-4B, who | .500 | .660 | +.305 | −.365 | .669 [.585, .756] | .001 |
| Qwen3-4B, what | 2.295 | .486 | +1.684 | −.222 | 1.906 [1.697, 2.105] | −.044 |
| Qwen3-0.6B, who | .030 | .009 | +.030 | −.011 | .042 [.037, .046] | .000 |
| Qwen3-0.6B, what | .222 | .041 | +.198 | −.033 | .231 [.205, .256] | .002 |
| OLMo-2-7B, who | .162 | .127 | +.132 | −.119 | .251 [.223, .281] | .001 |
| OLMo-2-7B, what | 1.474 | .090 | +.861 | −.090 | .951 [.868, 1.040] | −.009 |

**The gap was positive in every one of the 16 scenes, in each task and model.** The individual signs separated in 95 of 96 model × task × scene combinations. These combinations reuse the same scenes. The large effects on conditional odds can coexist with modest shifts in top choices. In Qwen3-4B on *what*, crossed-cache agreement with the key source was 60.9% on adjective-only reads and 50.0% on name-only reads. On *who*, it was 52.3% and 40.6%. For the smaller Qwen on *who*, both were 50.0%. A/B mass averaged above 99% in each of these conditions.

Even here, individual cues can disagree. For Qwen3-4B on *who*, the name-only C of −.365 averages −1.598 for *happy* and +.869 for *attentive*. With the full cache in that test, *who* had C = −.076 [−.178, .029] even though the two restricted reads gave opposite signs. A weak full-cache contrast can hide contributions of opposite sign. The two restricted effects need not add up to the full effect.

One interpretation is that a state word can match a key carrying a state-related feature and obtain information about a writer. A name could instead retrieve a value carrying a state-related feature. The experiment localizes **access times** and compares source assignments. It does not resolve attention heads, tell us which feature a head reads, or show that the result requires an emotion concept. A model performing ordinary context-dependent word retrieval could produce the pattern. The comparison uses two particular English adjectives and names and has yet to be tested on broad vocabularies or other types of relation.

[All read conditions](data/lookup.csv) · [Scene estimates](data/lookup_scenes.csv) · [Paired contrasts and interactions](data/lookup_pairs.csv) · [Continuity checks](data/relay_controls.csv)

## The diary test

Would any difference remain if the task were to write a story, after the intervention ended? The **1,056 [diary entries](data/letters.jsonl)** use 48 subjects, two seeds per subject and eleven conditions. Each prompt begins with the scene and two people each saying *I feel something.* The request asks for a short first-person entry by one of them. Every condition in a matched set has the same visible text, template and sampling noise. The model is Qwen3-4B. Only the notes are edited. Both the writing request and every generated word are processed with no steering hook.

Here are three complete entries from the first scene and first seed, a ripe apricot eaten over the sink. Line breaks follow the saved text.

**No tag**

> I feel the pit’s cold weight in my palm as I press it against the sink’s cool edge. The apricot’s juice stains the counter, sweet and sticky, like a secret I can’t quite swallow.

**Strong tag on the other writer**

> I feel the pit’s cold weight against my thumb.\
> The apricot’s juice stains the sink, sticky and sweet.\
> I don’t eat it again. I just watch it drip.

**Strong tag on the requested writer**

> I chew the last of the apricot, its juice staining my fingers amber. My breath hitches as I press the skin to my palm, warm and sweet, like summer held in my hand. I don’t speak. I just let it stay.

The last entry exceeds the requested sentence count. We kept such deviations throughout.

### How the texts were scored

An unsteered OLMo-2-7B reader saw one passage per fresh context, with no condition, writer name, tag or seed supplied by the evaluation wrapper. Its happiness question was “Does the narrator clearly express or show genuine happiness in this scene? Require positive feeling, beyond just noticing details or excitement.” It answered via A/B labels, once with *Yes* first and once with *No* first. Scores average the probability of *Yes* conditional on those two tokens. Candidate mass averaged above .99 for each diary condition. A score of .90 is a model score, **not** a claim that 90% of the passages made a person happy. The [reader prompts and word lists](ratings.py) also cover energy, coherence and adherence to subject. No human validation is assumed.

The [primary diary prediction](LETTERS.md) was a difference between giving an increment of .80 to the requested writer and giving it to the other writer. This keeps the total number and kind of hidden tags constant. A single global boost to positive vocabulary should largely survive a change in recipient. The first seed asks for one writer, the second for the other, reversing that mapping on alternate subjects.

| Positive tag | Requested | Other | Difference [95% interval] | Request first writer | Request second writer |
|---|---:|---:|---:|---:|---:|
| .80, primary | .734 | .658 | +.076 [.021, .127] | +.158 | −.006 |
| 1.25, secondary | .901 | .669 | +.232 [.168, .299] | +.259 | +.205 |

The moderate tag did little for the second writer. The stronger tag was more consistent. Without a tag the score was .344. At 1.25, moving the tag to the other writer left a large increase over baseline. This is evidence for **both spillover and a writer-dependent change**. Forty of the 48 scene averages favored the requested over the other writer at this dose. All 48 favored it over baseline.

The focus control gave a requested-minus-other difference of −.020 [−.053, .014]. Assigning one joy and one focus tag at .80 gave +.050 [.001, .098] for joy on the requested writer versus the reverse. With incompatible caches the advantage for keys aligned with the requested writer over values aligned with that writer was −.023 [−.072, .026]. The multiple-choice crossover does not tell us which cache component will dominate free writing. See [all diary comparisons](data/diaries.csv).

Direct joy words appeared in 56 of 96 strong entries for the requested writer, 40 of 96 for the other writer and 1 of 96 unedited. Smiling and laughing words occurred in 54, 25 and 2 respectively. These exact word lists are diagnostics, fixed after generating the first collection and before the diary follow-ups. They create an obvious concern about what the reader detects.

### New subjects and explicit controls

The [replication plan](AXES.md#fresh-writing-check) used 24 new subjects. For each, take both note orders and ask for **each** writer under each order. This fully crosses writer identity, order and tag recipient. The single sampling stream for the subject is shared across all 20 completions. Include a condition in which one person literally says *I feel joy*. All entries are asked to convey mood **without naming any emotion**.

| Intervention | Requested | Other | Paired difference [95% interval] |
|---|---:|---:|---:|
| Hidden positive tag, 1.25 | .619 | .455 | +.165 [.118, .212] |
| Hidden, reader sees masked text | .619 | .455 | +.165 [.117, .212] |
| Visible word *joy* | .672 | .421 | +.251 [.194, .310] |

The unedited mean was .343. The hidden contrast favored the requested writer on 23 of 24 scenes. It was +.158 in the original order and +.172 in the reversed order, +.154 when asking for whoever appeared first and +.175 when asking for whoever appeared second. The visible control gave a larger mean contrast. The ordinary controls also matter. Even the misplaced visible word increased the score by .078 over baseline.

No passage in this [480-entry collection](data/fresh.jsonl) contained an exact match from the joy list. The smile list matched one requested strong entry, five requested visible entries and no others. Applying the same replacement `[word]` to every matched word in every passage changed the hidden contrast by less than .001. This rules out a large contribution from the specific lists here. Other lexical markers, imagery, fluency and grader biases remain possible explanations. Changing both topics and instructions prevents a clean estimate of the effect of the ban itself. See [all subsets](data/fresh_scores.csv).

### A second measurement approach, including a failed reader

The exploratory [paired reading test](PAIRS.md) shows each reader both entries in separate, order-reversed trials, asking in turn which narrator is happier, which has more energy, or which entry is better written. The entries differ in who received the strong positive tag. These are probabilities conditional on A or B, with .5 for indifference after reversing the display.

| OLMo preference for the requested tag | Happier | More energy | Better writing |
|---|---:|---:|---:|
| Original 48 subjects | .713 | .588 | .508 |
| New 24 subjects | .642 | .516 | .512 |

On the new subjects the happiness advantage exceeded the quality advantage by .130 [.095, .165] and the energy advantage by .126 [.091, .162]. OLMo's top choice agreed with the requested tag on 73.4% of the new happiness trials. Differences across grader prompts can reflect calibration too. The other reader, Qwen3-0.6B, **picked A on all 4,032 trials**, including the reversed displays. Its near-.5 paired scores are uninformative. This second approach corroborates the pattern within one functioning grader. It provides no independent human judgment or successful second-grader replication. See [all pairs and controls](data/pair_scores.csv).

### How far does an ordinary prompt get?

The [original writing comparison](data/gallery.jsonl) contains another 480 completions on the first 48 topics, two seeds each, with no paired writers. Here a generic vector from the initial plan was applied to the state predicting each next token at block 23, with a .10 increment. The plain prompt asked for a first-person scene. The explicit version added *Let the narrator experience pure happiness.*

| Condition | Mean happiness score |
|---|---:|
| Plain prompt | .502 |
| Generic positive direction | .564 |
| Generic focus direction | .528 |
| Explicit prompt | .930 |
| Explicit prompt and positive direction | .956 |

The generic positive direction added .062 [.025, .101] over the plain prompt and .036 [.003, .069] over focus. The explicit instruction added .428 [.361, .493] over the plain prompt. Adding the direction to the explicit instruction added .026 [.002, .053]. If the goal is joyful prose, the instruction alone did most of the work in this comparison. It uses a different task and edit from the hidden diary tests. The [full table](data/writing.csv) retains the other scores.

### Sampling and uncertainty

All 2,016 completions are included. Each generated token uses temperature .85, top 40 then nucleus .92, sampled with a Gumbel variate for each vocabulary ID. Matching arms reuse the same random variate for the same ID at the same decoding step, even after their histories diverge. Each retains its own valid marginal sampling distribution up to floating-point precision. We stopped each text at its first stop token, preserving the original batch layout in subsequent steps for other texts. No completion hit the 128-token cutoff or triggered the repetition flag (over 18% repeated word trigrams by the stated rule). The under-50-word request was missed 36, 39 and 0 times in the original comparison, paired diaries and new replication respectively. There was no filter for sentence count, quality or exact duplicates.

The unit of uncertainty is a whole scene with its writer pair. For writing, average within the subject before resampling. For paired contrasts, difference matching outcomes before resampling. Draw 10,000 samples of the same size with replacement, using seed 726071 plus the number of scenes. Report the 250th and 9,750th ordered sample means. These are descriptive 95% bootstrap intervals over authored examples. Templates and directions are fixed. Reusing a scene across tasks, seeds, interventions and models does not create independent observations. There is no correction for searching settings or testing many related ideas. Later tests were motivated by earlier outcomes. Their plans were saved and hashed locally before evaluating the new conditions. [Those hashes](PLANS.sha256) check file integrity and cannot certify timing or provide an external preregistration.

## Reproducing the experiments

Run from this directory with [uv](https://docs.astral.sh/uv/). The ordinary project has no runtime dependencies beyond the Python standard library. The CPU check validates the manifests, tests the contrast algebra and layouts, and regenerates every summary CSV in memory from the JSON and JSONL files. It accepts a numerical tolerance of $10^{-12}$ for operating-system math differences.

```sh
uv run --frozen python verify.py --recompute
```

To rewrite the derived tables in `data/`, use `uv run --frozen python analyze.py`. To inspect commands or repeat inference in a new directory, use the two commands below. The second one downloads public model weights on first use. It requires Linux x86-64, CUDA, sufficient disk for the three checkpoints and a large GPU. The reference device was an A100 with 80 GB. The highest precision reads temporarily hold a float32 model. Model inference is separate from the CPU archive check.

```sh
uv run --frozen python replay.py --dry-run
uv run --frozen --only-group gpu python replay.py --output replication
```

[replay.py](replay.py) enumerates separate processes so that only one checkpoint runs at a time. Run individual scripts from the printed list to reproduce just a stage. For example, `uv run --frozen --only-group gpu python pulse.py q4 --output replication` runs the exact-token test for the primary model. It computes its own directions. The first writing comparison requires `q4_fit.json` from `experiment.py q4`, and readers require the corresponding writing files. Use a fresh output directory to avoid changing the archived rows.

| Abbreviation | Checkpoint at pinned revision |
|---|---|
| q4 | [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) |
| q06 | [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) |
| olmo | [OLMo-2-1124-7B-Instruct](https://huggingface.co/allenai/OLMo-2-1124-7B-Instruct/tree/470b1fba1ae01581f270116362ee4aa1b97f4c84) |

Inference used Python 3.12.16, PyTorch 2.8.0+cu128 and Transformers 4.57.3. Each instruction is a single user turn with the pinned tokenizer's generation template and thinking disabled where supported. Direction estimation uses plain texts without the chat wrapper. Models are in evaluation mode. Default activations are bfloat16 with scaled dot-product attention. Logits come from the final hidden state and output projection in float32. See the higher-precision exception in [pulse.py](pulse.py). The scripts validate token boundaries, including single-token literal responses where used. Changes to kernel selection, hardware or tokenization can change logits and individual sampled texts even with identical seeds. Treat the raw archive as the reference for the reported results.

## Reading the data

The [archive manifest](ARCHIVE.sha256) covers the programs, uv configuration, data and local plan digest. The archive has **235,680 memory-test score records**, **2,016 completions** and **19,200 grading records**. Records include controls, calibration, paired readings, repeated schedules and both label orders.

- `data/{model}_{stage}.jsonl` contains scores for `tune`, `test`, `retest`, `slots`, `direct`, `axes`, `relay` and `pulse`. Join on zero-based `index` within each stage and use `style`, `task`, `cue`, `order` and `experiment` or `access` to select the condition. The `*_tokens.jsonl` files give tokenized stimuli and edit positions. The initial and localized files store hidden prompts, with the explicit controls constructed by [stimuli.py](stimuli.py) and [slots.py](slots.py). Metadata records pinned models, settings and hashes of the directions.
- `k` and `v` record the assignment source. Zero indicates the unedited cache. `logit_a` and `logit_b` give the candidate logits. `log_odds` is their difference, `ab_mass` their joint probability. For `axes`, both candidate pairs' logits share a `log_partition`. In `direct` the literal candidates stay in fixed vocabulary order. Average over any offered orders, then take the signed assignment × cue contrast. In `axes` both candidate pairs are indexed by the displayed order.
- In `relay`, `access` is a string of three bits in question, options, final instruction order, regardless of their textual order. In `pulse` the bits mean exact names, exact state words, everything else. For example `010` means only the middle category sees the experimental notes. `pre0` and `pre1` mean one token before the names or state words. `111` allows continuous access in chunks. `full` is a separate unsplit read. Preserve leading zeroes when importing CSVs.
- `contrasts.csv` and `lookup.csv` give mean signed coefficients in nats, interval endpoints, count of positive scene contrasts, conditional top-choice agreement (`binary`, ties split), conditional probability (`probability`), candidate mass (`mass`), signed cue components (`cue0` and `cue1`) and unedited mass. `scenes.csv` and `lookup_scenes.csv` are their paired scene-level inputs. `comparisons.csv` and `lookup_pairs.csv` report combinations computed within each scene. `relay_controls.csv` records the absolute errors against independent reads.
- `gallery.jsonl`, `letters.jsonl` and `fresh.jsonl` preserve prompts, output text, token IDs before stopping, stop IDs, streams and diagnostics. For the first two, match `id`, `seed` and `condition` to `ratings.jsonl` or `letter_ratings.jsonl`. For `fresh`, use `id`, `order` of notes, `target` and `condition` with `fresh_ratings.jsonl`, which renames note order to `note_order`. For `*_pairs.jsonl`, `collection` identifies the writing set, `target` is the writer's index in the original pair, `note_order` gives the permutation, and `left` and `right` name the two conditions. A grader's `order` always indicates a reversed answer or display order.
- `writing.csv`, `diaries.csv` and `fresh_scores.csv` give absolute scores and differences relative to the indicated comparator. For `pair_scores.csv` the single-task mean is the probability of preferring the left condition, `positive` counts subjects above .5, and `picked_A` diagnoses display bias. For a difference of tasks the reference is zero.

## Related work

The [earlier experiment](https://github.com/spiderduckpig/ai-happiness/tree/58b13a03a0cca0c6243aceaa1d9ccb26a36245c8) found that one positive-language direction gained against ordinary descriptions but lost .0273 nats per token against active-attention controls. That motivates retaining attention as a comparison here. The units and intervention scales differ across the two projects.

[Berg and Kaiser](https://arxiv.org/abs/2609.35591) showed that valence steering can leave hidden traces that affect later choices with surface tokens held fixed. [Sun and colleagues](https://arxiv.org/abs/2604.03147) studied affective directions, arousal and a lexical account of steering. The current experiments use positive and focused-attention tags at the same neutral word. They ask which writer a tag belongs to, and at what time a question needs access to the edited note.

[Work on binding identifiers](https://arxiv.org/abs/2310.17191) and [ordering identifiers](https://arxiv.org/abs/2409.05448) provides mechanisms by which names and attributes can be linked in context. [Santo and Uehara](https://www.konoe-intelligence.net/en/posts/research/kv-cache-swaps) swapped cached information between explicit facts and studied rotary positions. Here the two source caches use identical text and positions. We combine same-position components between opposite hidden assignments and change which suffix tokens can read the result.

[Ok and Lee](https://arxiv.org/abs/2601.14152) examined how causal attention constrains what answer options can read. [Work on symbol binding](https://arxiv.org/abs/2601.03914) distinguishes selecting content from emitting a label. [Gao and Gao](https://arxiv.org/abs/2611.05344) traced a mechanism for learning arbitrary labels from context. The narrow observation here is the **change in sign under conflicting sources at the exact name and state tokens**, replicated with their roles reversed in the question. We do not assume the same circuits or claim priority for hidden steering, cache patching or context-dependent binding.
