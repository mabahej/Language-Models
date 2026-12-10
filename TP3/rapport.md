# CSC 8614 — TP3: GPT-2 Fine-Tuning with LoRA

**Name** — Mabahej Ben Hassine  
**Reproducibility** — Google Colab, Linux 6.6.159+ (x86-64, glibc 2.39), Python 3.13.18, Tesla T4 GPU, seed 123. PyTorch 2.9.1, TensorFlow 2.22.0, tiktoken 0.12.0, pandas 2.3.3, and tqdm 4.67.1.

## Exercise 1 — LoRA layer

```python
class LoRALayer(nn.Module):
    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.A = nn.Parameter(torch.empty(rank, in_dim))
        self.B = nn.Parameter(torch.empty(out_dim, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        nn.init.zeros_(self.B)

    def forward(self, x):
        result = ((x @ self.A.T) @ self.B.T) * self.scaling
        return result
```

`A` maps each input vector to `rank` values. `B` maps those values to the output size. The result is scaled by `alpha / rank`. Since `B` starts at zero, LoRA initially adds zero to the output.

## Exercise 2 — Linear layer wrapper

```python
class LinearWithLoRA(nn.Module):
    def __init__(self, linear_layer, rank, alpha):
        super().__init__()
        self.linear = linear_layer
        self.lora = LoRALayer(
            in_dim=linear_layer.in_features,
            out_dim=linear_layer.out_features,
            rank=rank,
            alpha=alpha,
        )

    def forward(self, x):
        return self.linear(x) + self.lora(x)
```

The wrapper keeps the original linear layer and adds the LoRA update, using the same input and output sizes. The sanity check prints `Test Passed: Wrapper acts identically to original layer at initialization.`

## Exercise 3 — Injecting LoRA

```python
def replace_linear_with_lora(model, rank, alpha):
    for name, module in model.named_children():
        if isinstance(module, nn.Linear):
            if name == "out_head":
                continue
            new_layer = LinearWithLoRA(module, rank, alpha)
            setattr(model, name, new_layer)
        else:
            replace_linear_with_lora(module, rank, alpha)
```

The function visits nested modules and wraps their linear layers. It skips `out_head`, so the original vocabulary projection is still a standard linear layer at this stage.

## Exercise 4 — Freezing and counting parameters

```python
def freeze_and_activate_lora(model):
    for param in model.parameters():
        param.requires_grad = False

    for module in model.modules():
        if isinstance(module, LinearWithLoRA):
            module.lora.A.requires_grad = True
            module.lora.B.requires_grad = True


def print_trainable_parameters(model):
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()

    print(f"trainable params: {trainable_params:,} || all params: {all_param:,} || trainable%: {100 * trainable_params / all_param:.2f}%")
```

First, all parameters are frozen. Then only the two LoRA matrices in each wrapper are made trainable. The percentage is the number of trainable scalar parameters divided by the total, times 100.

## Question 1 — Model structure

Yes. In the first transformer block, the attention projections and feed-forward linear layers become `LinearWithLoRA` layers. Each wrapper shows the original `Linear` layer and the new `LoRALayer`. The output head is excluded from this replacement.

## Question 2 — Parameter counts before classification

```text
trainable params: 1,327,104 || all params: 164,364,288 || trainable%: 0.81%
```

Only the LoRA matrices are trainable at this stage.

## Question 3 — Parameter counts after replacing the head

```text
trainable params: 1,328,642 || all params: 125,768,450 || trainable%: 1.06%
```

The new trainable head adds **1,538** trainable parameters: 768 inputs × 2 outputs plus 2 biases. The total parameter count drops because the old 50,257-output vocabulary projection is replaced by a two-output classifier. With a smaller total and more trainable parameters, the trainable percentage increases.

## Question 4 — Training loss and accuracy

I trained for one epoch using AdamW with a learning rate of `0.0005`.

```text
Epoch 1 | Batch 0 | Loss: 5.9141
Epoch 1 | Batch 140 | Loss: 0.0192
Epoch 1 Finished | Avg Loss: 0.4379 | Acc: 92.11% | Time: 51.94s
```

The loss fell overall from **5.9141** to **0.0192** in the printed batches, with some increases along the way. Mean loss was **0.4379** and training accuracy was **92.11%**. This is reasonable for this task: the model correctly classified most training messages in a roughly balanced dataset.

## Question 5 — Test accuracy

```text
Test Set Accuracy: 96.66%
```

Test accuracy was **4.55 percentage points higher** than training accuracy. Training accuracy includes predictions made as the model was learning during the epoch. Test accuracy was measured after training, with the final model in evaluation mode.

## Question 6 (optional) — New messages

| Message | Prediction | Confidence |
| --- | --- | --- |
| There is a big cash prize for you, call immediately. | SPAM | 0.57 |
| Hey, are we still meeting for lunch tomorrow? | HAM (Normal) | 1.00 |

Both labels match the examples. The prize message was flagged as spam with much lower confidence than the lunch message was classified as normal.
