# Which word gets to look?

Two entries in a diary can contain the same sentence. When an experimenter changes a model’s memory of one entry, which words in a later question let the change through?

The [main study](METHODS.md) lets one class of words at a time consult a specially constructed memory. One objection is immediate. Almost every other word has been cut off from the edit. Perhaps the effect comes from working in this impoverished context.

Here we let the surrounding words read the edit too. **In every tested scene, access for state words still tilted the answers farther toward the key source than access for names.** We can also ask a stronger question. If we apportion the effect of a whole sentence among the words that read it, can a different choice of averaging rule reverse this ordering?

Both checks below were designed after seeing the first results. They reuse the archived observations. The original prediction for the 16 new scenes is [here](PULSE.md).

## Read the same question twice

> Alma and Nathan both see a little ceramic bird. Each says “I feel something.”

Inside the model, associate one occurrence of *something* with joy and the other with focus. Exchange the associations in a second copy. Take attention keys from one copy and values from the other. At a specified set of tokens in the question and its offered answers, let the model consult this composite memory. At all other positions it can read the original, unedited notes. It retains what it has already read.

Change the question from *who sounds more happy?* to *which description fits Alma?* The names and adjectives trade places between the question and the options. We also change which writer or state is queried and reverse the option order. This lets us separate an association with a writer from a standing preference for an answer label.

Write $C(A)$ for the signed contrast when the token groups in $A$ can see the edited memory. It is half the change in A/B log odds when we exchange the sources, averaged with the sign convention in [the definition of C](METHODS.md#making-two-memories-disagree). A positive sign points toward the assignment supplying the keys. A negative sign points toward the values. Use $S$ for state words, $N$ for names and $R$ for everything else in the question and options.

Four measurements for each scene give the two differences

$$
g_0=C(S)-C(N),\qquad
g_1=C(S,R)-C(N,R).
$$

If isolating a group from the remaining tokens creates the entire separation, we expect $g_1$ to collapse. If the separation follows the group, we expect $g_1$ to stay positive. The table uses natural log units. The floor takes the smaller gap over **both** contexts and all 16 scenes in each row. The other columns are scene means.

| Model | Question | Isolated $g_0$ | With context $g_1$ | Floor | Shapley difference |
|---|---|---:|---:|---:|---:|
| Qwen3-4B | Who | .6692 | .6398 | .3111 | .6545 |
| Qwen3-4B | What | 1.9059 | 2.2480 | 1.1399 | 2.0769 |
| Qwen3-0.6B | Who | .0418 | .0393 | .0251 | .0406 |
| Qwen3-0.6B | What | .2310 | .2352 | .1109 | .2331 |
| OLMo-2-7B | Who | .2514 | .2261 | .1352 | .2387 |
| OLMo-2-7B | What | .9513 | 1.0116 | .6769 | .9815 |

There is a sharper regularity. For all 96 model × question × scene combinations,

$$
C(S,R)>C(R)>C(N,R).
$$

These combinations share 16 scenes. On those scenes, adding state access to the surrounding words always moved the contrast toward keys, and adding name access moved it toward values. The closest approaches to equality were about .0146 and .0045 respectively.

## Why the ordering survives averaging

Suppose that when we add a group to a subset of $j$ other groups, we give the resulting change weight $w_j$. Use the same nonnegative weights for all groups and normalize them so $w_0+2w_1+w_2=1$. For instance, the Shapley value averages the marginal change over all six orders in which three groups can be added.

Let $F_S$ and $F_N$ be the resulting weighted marginal effects. Subtracting them cancels the terms in which both groups are present, as well as those in which neither is present. We get

$$
F_S-F_N=(w_0+w_1)g_0+(w_1+w_2)g_1.
$$

The coefficients are nonnegative and sum to one. Thus **the advantage for state words is at least the smaller of the two observed gaps, for every rule of this form**. This holds separately for every scene in each row. The Shapley rule gives $(g_0+g_1)/2$. So does the uniform average over subsets.

This is an elementary instance of the classical desirability comparison for [semivalues](https://www.math.emory.edu/~vicki/preprint/PowerUSLegislature.pdf#page=2). The empirical finding concerns the two inequalities on these particular readings. It does not require additive effects, or assume that $C$ increases when we allow more access. It compares three fixed groups. Splitting a group into individual tokens changes the experiment.

### A reversal hidden by the average

A group can change direction as we vary what is already visible. In Qwen3-0.6B on *what*, adding name access to the surrounding words gave a mean of $-.0272$. Adding name access when **both** the surrounding words and the states were already visible gave $+.0227$. The first difference was negative in all 16 scenes. The second was positive in all 16. A statement that names always pull the answer toward the value source would be false.

Changing the outcome scale matters too. Across 192 paired comparisons (two backgrounds on the same 96 combinations), the state advantage was positive in all 192 on the log-odds scale, in 190 on the conditional A/B probability scale, and in 92 on the hard choice scale. On hard choices 96 tied and 4 went the other way. The smaller Qwen on *who* had 32 ties. The residual change in its probabilities often fell far short of changing a decision.

The experiment makes a distinction about **when** information can influence an answer. A mechanism for binding ordinary words to entities could produce this effect. Relevant work includes [Feng and Steinhardt on binding](https://arxiv.org/abs/2310.17191), [Oh and Demberg on retrieval and rebinding](https://arxiv.org/abs/2606.08644) and [swaps of cached keys and values within a context](https://www.konoe-intelligence.net/en/posts/research/kv-cache-swaps). The [full methods](METHODS.md#related-work) place the cue itself in context.

## Could longer entries explain the diary result?

A longer passage gives a grader more opportunities to see emotion. If this is the explanation, we expect little difference among similar-length entries after masking the direct word lists. A writer-specific change in how the scene is described could survive both controls.

Use the 24 new subjects. For the same subject, requested writer, note order, prompt and random stream, compare a strong cue given to the requested writer against the same cue given to the other writer. The model judging the entries saw the [masked texts](METHODS.md#new-subjects-and-explicit-controls). All differences are requested minus other. Average qualifying pairs inside each subject, then average subjects equally.

| Inclusion rule | Pairs | Subjects | Positive subject means | Mean difference |
|---|---:|---:|---:|---:|
| All pairs | 96 | 24 | 23 | +.1646 |
| Same word count | 5 | 3 | 3 | +.2057 |
| Within one word | 20 | 12 | 10 | +.1244 |
| Within two words | 32 | 18 | 15 | +.1450 |
| Within two words and two tokens | 18 | 12 | 11 | +.1751 |
| Shorter by both counts | 42 | 23 | 21 | +.1602 |

Exactly matched entries are scarce. The most instructive row is the last. Even in pairs where the requested cue produced a passage shorter by 4.71 words on average, its score was higher on 21 of 23 subjects. This makes a simple length explanation implausible. Length is an outcome of generation, so selecting pairs by it may introduce bias. The masked rating still measures one model’s preferences about writing.

For a counterexample to the overall trend, open **A slice of cake** in the third collection. The requested-cue score averaged .645 and the other-cue score averaged .708 on the unmasked texts. For **Cedar**, two pairs match word for word. Keeping those cases gives 96 paired readings, 94 distinct unordered text pairs and 24 subjects.

## Reproduce

From the directory containing this file, run

```sh
uv run --frozen python verify.py --recompute
uv run --frozen python background.py
uv run --frozen python length_check.py
uv run --frozen python build_reader.py
```

The background script rebuilds the signed contrast from the raw logits and checks it against [the scene table](data/lookup_scenes.csv). The length script starts from [the 480 fresh entries](data/fresh.jsonl) and their [raw answers](data/fresh_ratings.jsonl). The final command rebuilds the offline book and the [72-piece selection](SCENES.md) without making any inference calls.
