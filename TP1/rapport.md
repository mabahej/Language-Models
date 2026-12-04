# CI1 — Language Models with GPT-2

**Name** — Mabahej Ben Hassine  
**Reference environment** — Debian GNU/Linux 13 (x86-64, CPU), Python 3.12.16  
**Libraries** — Transformers 4.57.6, PyTorch 2.8.0+cpu, Plotly 6.5.2, scikit-learn 1.8.0, pandas 2.2.3  
**Installation and activation** (from the repository root)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r TP1/requirements.txt
```

The screenshots for 3b, 3c and 4b come from the Windows run. The numerical outputs in Question 4 are from that Windows run. The tokenizer and greedy screenshots, PCA variance figures and beam timings come from the Debian reference run.

## Question 2 — GPT-2 tokenizer

### 2a — Token list and the space marker
![Tokenizer script run in a notebook with tokens and IDs](img/ex1_tokenizer.png)

```text
['Art', 'ificial', 'Ġintelligence', 'Ġis', 'Ġmet', 'amorph', 'osing', 'Ġthe', 'Ġworld', '!']
```

The `Ġ` prefix represents a leading space in GPT-2’s byte-to-Unicode mapping.  
For example, `Ġintelligence` decodes to `' intelligence'`.  
A word at the start of the input has no preceding space, so its first token has no `Ġ`.  
Encoding the space as part of the token allows GPT-2 to reconstruct the original spacing.

### 2b — Token IDs and individual decoding
![alt text](img/2B.png)


```text
Token IDs: [8001, 9542, 4430, 318, 1138, 37670, 2752, 262, 995, 0]
```

| Token | ID | Decoding or remark |
| --- | ---: | --- |
| `Art` | 8001 | Beginning of `Artificial` |
| `ificial` | 9542 | Remainder of `Artificial` |
| `Ġintelligence` | 4430 | One leading space |
| `Ġis` | 318 | One leading space |
| `Ġmet` | 1138 | First fragment of `metamorphosing`, with a leading space |
| `amorph` | 37670 | Internal fragment |
| `osing` | 2752 | Final fragment |
| `Ġthe` | 262 | One leading space |
| `Ġworld` | 995 | One leading space |
| `!` | 0 | Separate punctuation token |

A token is a vocabulary entry represented here as a string. Its ID is the integer index used by the model for embedding lookup and next-token prediction.

### 2c — How GPT-2 splits words, punctuation and spaces

- `intelligence` and `world` each fit in one token with their preceding space. Frequent adjacent byte sequences can be merged into complete words by BPE.
- `Artificial` and `metamorphosing` use two and three tokens respectively. BPE reuses learned fragments when the complete form does not match a single vocabulary entry.
- `!` is a standalone token in this input. The spaces before words such as `the` are carried by the following token.

### 2d — Tokenizing `antidisestablishmentarianism`
![alt text](img/2d.png)

The second sentence contains the long word as `['Ġant', 'idis', 'establishment', 'arian', 'ism']`, for **5 sub-tokens**.  
The first fragment carries the leading space and the following period is separate.  
Byte-level BPE applies merges learned from frequent adjacent symbols.  
The whole word splits into reusable units such as `establishment` and `ism`.  
The resulting boundaries reflect learned merges and can differ from linguistic morpheme boundaries.

## Question 3 — Learned positional embeddings

### 3a — Matrix shape and model configuration
![alt text](img/3a.png)

```text
Shape position embeddings: torch.Size([1024, 768])
n_embd: 768
n_positions: 1024
```

Each of the 1,024 rows is a learned position vector with 768 components. GPT-2 adds the vector at each position to the token embedding. In a single forward pass this model supports positions 0 through 1023, and its causal mask allows a token to attend only to itself and earlier tokens. For generation, the prompt and the continuation share that context budget.

### 3b — PCA of the first 50 positions (0–49)

![PCA of the first 50 GPT-2 position vectors](img/positions_50.png)

Position 0 is visibly separated from most other positions in this projection.  
Positions 1 and 2 sit near the left end of the main sequence.  
The remaining points form a curved trajectory that moves from left to right with increasing position.  
The spacing between projected points generally tightens toward the later positions.  
The two components explain 85.4% of the variance within these 50 vectors.

The embedding vectors have 768 components. PCA projects them onto the two directions of greatest variance so that patterns among the positions can be inspected visually. The interactive plot is saved as `TP1/positions_50.html`.

### 3c — PCA of positions 0–200 and comparison

![PCA of GPT-2 position vectors 0 through 200](img/positions_200.png)

The larger range makes a broad, nearly circular trajectory visible.  
The early points occupy the upper and right sides, and later points curve around the lower and left sides.  
The direction of increasing position remains visible in the color gradient, though nearby labels are more crowded.  
A separate PCA is fitted for each range, so the orientation and scale of their plotted coordinates can differ.  
The two components explain 82.6% of the variance in the larger range. The interactive plot is saved as `TP1/positions_200.html`.  

One hypothesis is that nearby positions often have similar learned vectors.  
The trajectory bends over the wider range, suggesting that positional changes involve more than one direction in embedding space.  
The separation of position 0 in the short-range plot may reflect a distinctive start-of-sequence position.  
Some distinctions can lie in the remaining 766 dimensions even when two positions look close in the plot.  
The evidence here covers the plotted positions and does not establish a periodic pattern across the full context.

## Question 4 — Conditional probabilities and perplexity

### 4a — Token probabilities and causal alignment

```text
1 'ificial' 1.920e-05
2 ' intelligence' 1.505e-01
3 ' is' 1.955e-01
4 ' fascinating' 6.504e-04
5 '.' 1.773e-01
```

GPT-2’s logits at position `t-1` use the prefix through that position. Their softmax gives the distribution for the next token, at position `t`. The first token is supplied as context and is excluded from all scores because the script adds no beginning-of-sequence token.

### 4b — Total log-probability and perplexity

| Sentence | Scored tokens | Total log-probability | Perplexity |
| --- | ---: | ---: | ---: |
| Artificial intelligence is fascinating. | 5 | −23.454888 | 108.959636 |
| Artificial fascinating intelligence is. | 5 | −42.164627 | 4,595.925435 |
| L'intelligence artificielle est fascinante. | 10 | −59.481438 | 383.041665 |

![Windows terminal output showing sentence log-probabilities and perplexities](img/ex3_scores_windows.png)

Perplexity is the exponential of the mean negative log-probability of the observed tokens.  
For the first sentence, the mean negative log-probability is 4.690978 nats per scored token.  
Perplexity is also the reciprocal of the geometric mean probability assigned to those tokens.  
A model assigning equal probability to 109 alternatives at every step would have a perplexity of 109.  
A lower value means the model assigned greater probability to the observed continuation on average.  
Individual probabilities can vary substantially, as they do for `ificial` and ` is` here.

### 4c — Effect of English word order

The reordered sentence has about **42.2 times** the perplexity of the original English sentence.  
The model has learned common sequences such as `artificial intelligence` and `is` followed by a complement.  
Reordering these words changes the prefix against which each subsequent token is scored.  
In particular, `is.` ends the sentence in a context that usually calls for a complement.  
The gap reflects the model’s learned distribution over token sequences. Perplexity measures how expected a sequence is under the model and can also respond to word choice and context.

### 4d — Comparison with the French sentence

The French sentence’s perplexity of **383.041665** falls between the two English results. GPT-2 was trained primarily on English web text, so French continuations can be less familiar even when the sentence is grammatical. The French sentence also produces a different set and number of sub-tokens. With one sentence per condition, the experiment measures these particular examples.

### 4e — Ten most likely next tokens after `Artificial intelligence is`

```text
' a' 1.204e-01
' the' 5.254e-02
' not' 4.324e-02
' an' 3.092e-02
' now' 2.062e-02
' one' 1.891e-02
' also' 1.880e-02
' already' 1.716e-02
' becoming' 1.606e-02
' just' 1.422e-02
```

These are plausible starts to a continuation. For instance, ` a` can introduce a noun phrase and ` not` can start a negation. All ten tokens start with a space as part of the token. The top ten contain no standalone space or punctuation token.

## Question 5 — Text generation

### 5a — Seed and prompt

The base seed is **42**. The five sampling runs use seeds **1–5**, and the controlled comparisons reset to seed **1** before each run. Resetting the seed makes the random draws reproducible under the same runtime conditions. All runs use the prompt `The future of artificial intelligence is` and a maximum total length of **50 tokens**, including the prompt.

### 5b — Greedy decoding and three reruns

```text
The future of artificial intelligence is uncertain.

"We're not sure what the future will look like," said Dr. Michael S. Schoenfeld, a professor of computer science at the University of California, Berkeley. "But we're not
```

All three reruns matched the first generation token for token.  
Greedy decoding selects the highest-probability token at each step.  
With the same prompt and model, this path is deterministic.

![Notebook execution showing the greedy output and three identical reruns](img/ex4_greedy.png)

### 5c — Sampling with temperature, top-k and top-p

Settings were temperature **0.7**, top-k **50** and top-p **0.95**.

**Seed 1**

```text
The future of artificial intelligence is up in the air, and the future of artificial intelligence is now about to change. For now, we're just waiting for the technology to be perfected so that we can take it to the next level.

The
```

**Seed 2**

```text
The future of artificial intelligence is not clear, but that could change. The early progress of AI has been largely due to the ability to do some things fairly quickly, like calculate things, but the future is not clear. The early progress of AI has
```

The two samples take different directions, discussing future uncertainty and early AI progress.  
The greedy run takes a news-like direction and introduces a quoted speaker.  
The samples remain broadly on topic in these examples.  
Both repeat wording, including the prompt in seed 1 and “The early progress of AI has” in seed 2.  
Across the five runs, some continuations shift into dialogue or an advertisement break.

Temperature scales the logits before sampling. At 0.7 it favors high-scoring tokens. Top-k caps the candidate pool at 50 tokens. Top-p keeps the smallest high-probability prefix whose cumulative mass reaches 0.95 after the top-k filter.

### 5d — Repetition penalty

The unpenalized run is **seed 1 in 5c** above, with penalty 1.0. The comparison below changes only the penalty to 2.0.

```text
The future of artificial intelligence is up in the air, and it may not be as interesting or useful to us humans. But we're going down a path where our ability for thinking about things could become less important than ever before."
 (Photo:
```

The full opening phrase is repeated in the baseline and occurs only once with the penalty. The penalized sample uses different wording, but “our ability for thinking” is awkward and it ends with an abrupt photo-caption fragment.

### 5e — Temperature 0.1 versus 2.0

Both runs use seed 1, top-k 50, top-p 0.95 and repetition penalty 1.0.

**Temperature 0.1**

```text
The future of artificial intelligence is uncertain. But the future of artificial intelligence is not.

The future of artificial intelligence is not.

The future of artificial intelligence is not.

The future of artificial intelligence is not.

The
```

**Temperature 2.0**

```text
The future of artificial intelligence is up in the air again in 2014 as Google unveils its new platform called MachineStory-AI called Watson from the Stanford Institute for Artificial Intelligence (SetBorg). For IBM and for everyone trying to get their heads in
```

At 0.1, most of the probability concentrates on the top choices at each step.  
The opening is straightforward, but the model loops through the same sentence.  
At 2.0, more alternatives have a meaningful chance of being sampled.  
The output introduces several proper names and shifts more abruptly between ideas.  
The higher temperature increases variety in this pair, while the lower temperature makes the generation more predictable.  
The top-k and top-p filters still limit the candidates at both temperatures.

### 5f — Beam search with five beams

**Five beams**

```text
The future of artificial intelligence is in the hands of the next generation of scientists and engineers.

The future of artificial intelligence is in the hands of the next generation of scientists and engineers.

The future of artificial intelligence is in the hands of
```

Beam search retains several candidate prefixes and ranks them by cumulative score, with length normalization used when comparing completed candidates. Greedy commits to a single local choice, and sampling draws from the filtered distribution. The five-beam result uses a generic opening and repeats an entire sentence. The sampling examples cover a wider range of continuations, and the greedy example develops a quotation.

### 5g — Timing beam search with 5, 10 and 20 beams

| Beams | Generation time | Total tokens |
| ---: | ---: | ---: |
| 5 | 2.046 s | 50 |
| 10 | 2.563 s | 50 |
| 20 | 3.275 s | 50 |

Times are single CPU measurements with four PyTorch threads, a 50-token cap and `early_stopping=True`. They cover the `generate` call only. The 20-beam run took about 1.6× as long as the five-beam run. At each step, a wider beam evaluates and ranks more continuations and carries more candidate states. Batching can share some execution overhead across those candidates.
