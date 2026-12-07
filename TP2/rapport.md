# CSC 8614 — TP2: Fine-tuning GPT-2 for Spam Detection

## Question 1 — Reproducibility

**Name** — Mabahej Ben Hassine  
**Environment for the reported run** — Windows, CPU, Python 3.14.0, VS Code notebook kernel.  
**Libraries used** — PyTorch, TensorFlow, tiktoken, pandas, and tqdm. The earlier Windows setup installed TensorFlow 2.22.0. The attached run did not print the exact versions of the other installed packages.  
**Seed** — 123 for PyTorch and for the pandas split.


## Question 2 — Structure of `settings`

`settings` is a Python dictionary with five architecture settings.

```text
{'n_ctx': 1024, 'n_embd': 768, 'n_head': 12, 'n_layer': 12, 'n_vocab': 50257}
```

## Question 3 — Structure of `params`

`params` is a nested Python dictionary. Its keys, printed in sorted order, are `b`, `blocks`, `g`, `wpe`, and `wte`. `blocks` is a list of 12 dictionaries. Each block contains `attn`, `ln_1`, `ln_2`, and `mlp`. The numeric values are NumPy arrays. For example, `wte` has shape `(50257, 768)`, `wpe` has shape `(1024, 768)`, and `g` and `b` each have shape `(768,)`. The first block's combined Q/K/V weight has shape `(768, 2304)`.

## Question 4 — Configuration mapping

`settings` uses OpenAI's field names. The constructor and transformer blocks use the following keys.

| GPTModel key | Source | Value |
| --- | --- | ---: |
| `vocab_size` | `settings["n_vocab"]` | 50,257 |
| `context_length` | `settings["n_ctx"]` | 1,024 |
| `emb_dim` | `settings["n_embd"]` | 768 |
| `n_heads` | `settings["n_head"]` | 12 |
| `n_layers` | `settings["n_layer"]` | 12 |
| `drop_rate` | Instructor setting | 0.1 |
| `qkv_bias` | Instructor setting | `True` |

## Question 5.1 — Shuffling before splitting

`frac=1` uses all rows and returns them in shuffled order. Shuffling before the 80/20 split reduces ordering effects from the original file. `random_state=123` reproduces the same order and split. This is a random split without stratification, so the two class ratios can differ.

## Question 5.2 — Class balance

| Split | Ham | Spam | Total |
| --- | ---: | ---: | ---: |
| Training subset | 1726 (86.30%) | 274 (13.70%) | 2,000 |
| Test | 965 (86.55%) | 150 (13.45%) | 1,115 |

Ham dominates the training set. A classifier can get high overall accuracy by predicting ham often, while missing spam. The weighted loss gives spam a weight of approximately **6.30**, with ham weighted 1. I report spam recall alongside overall accuracy to track how many true spam messages are caught.

## Question 6 — Data loaders

Both loaders use batch size 16. The training loader shuffles its rows each epoch and the test loader uses a fixed order. The first input batch has shape `[16, 120]`, and the label batch has shape `[16]`. The inputs are padded or truncated to 120 tokens.

## Question 7 — Number of batches

I used the first 2,000 shuffled training messages from the original 4,457-message training split, following the instructor’s example. With batch size 16, this gives **125 training batches per epoch** and **375 optimizer steps over three epochs**. The full 1,115-message test set gives **70 batches**, with 11 messages in the final batch.

## Question 8.1 — Number of classes

`num_classes = 2`. Label 0 is ham and label 1 is spam.

## Question 8.2 — Original and new output heads

```text
Original output head: Linear(in_features=768, out_features=50257, bias=False)
New output head: Linear(in_features=768, out_features=2, bias=True)
```

## Question 8.3 — Freezing the pretrained model

Freezing the pretrained parameters preserves the representations learned by GPT-2 and avoids computing or storing gradients for most weights. The classifier head and `model.trf_blocks[-1].norm2` remain trainable, as specified by the notebook. The frozen layers still perform their forward computations.

## Question 9 — Training loop

| Subquestion | Completed operation |
| --- | --- |
| 9.1 | `optimizer.zero_grad()` clears gradients from the previous batch. |
| 9.2 | `torch.nn.functional.cross_entropy(last_token_logits, targets, weight=class_weights)` uses each message’s last non-padding token and upweights spam. |
| 9.3 | `loss.backward()` computes gradients for the trainable parameters. |
| 9.4 | `optimizer.step()` updates those parameters with AdamW. |
| 9.5 | `calc_accuracy` selects the last non-padding token and reports overall accuracy and spam recall on each split after every epoch. |

The corrected code uses `inputs != 50256` to locate the last real token of each right-padded message. Training, evaluation, and single-message inference all use the two class scores at that position.

## Question 10 — Learning trend

AdamW used a learning rate of `5e-5`, weight decay of `0.1`, batch size 16, and three epochs.

| Epoch | Mean training loss | Train accuracy | Train spam recall | Test accuracy | Test spam recall |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4.3265 | 13.70% | 100.00% | 13.45% | 100.00% |
| 2 | 1.5261 | 60.45% | 81.75% | 61.08% | 84.00% |
| 3 | 0.6853 | 85.55% | 68.98% | 87.00% | 69.33% |

Mean training loss fell from **4.3265 to 0.6853** over three epochs, with fluctuations between batches. In epoch 1, the model labeled every test message as spam. By epoch 3, it correctly identified **104 of 150 spam messages** and **866 of 965 ham messages**. The model learned to distinguish the two classes, although it still missed **46 spam messages**. An always-ham classifier would achieve **86.55% accuracy** and catch zero spam messages. The trained model reached **87.00% accuracy** while catching **69.33%** of spam.

![Notebook output showing training loss and both accuracy metrics](img/q10_training.png)

## Question 11 (optional) — One epoch versus three

I compared the same seeded run after one epoch and after three epochs, with the dataset, batch size, and learning rate fixed. Test accuracy rose by **73.55 percentage points**, while spam recall fell by **30.67 percentage points** from its initial all-spam result. Mean training loss fell from **4.3265 to 0.6853**.
![alt text](img/11_epochs.png)
## Question 12 (optional) — Testing my own messages

| Message | Prediction |
| --- | --- |
| Congratulations! You won a free £500 gift card. Text CLAIM now to collect your prize. | **NOT SPAM** |
| Hi, I’ll be ten minutes late. Can we meet outside the library at 6? | **NOT SPAM** |

The model correctly classified the ordinary message as ham. It also labeled the prize message as ham, giving a false negative on this example. Inference uses the last non-padding token, just as training and evaluation do.

