from time import perf_counter

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

SEED = 42
torch.manual_seed(SEED)

model = GPT2LMHeadModel.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model.generation_config.pad_token_id = tokenizer.eos_token_id

prompt = "The future of artificial intelligence is"
inputs = tokenizer(prompt, return_tensors="pt")

print("Greedy decoding")
outputs = model.generate(
    **inputs,
    max_length=50,
)

text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(text)

for run in range(2, 5):
    repeated = model.generate(**inputs, max_length=50)
    print(f"Greedy run {run} identical:", torch.equal(outputs, repeated))


def generate_once(seed, temperature=0.7, repetition_penalty=1.0):
    torch.manual_seed(seed)
    out = model.generate(
        **inputs,
        max_length=50,
        do_sample=True,
        temperature=temperature,
        top_k=50,
        top_p=0.95,
        repetition_penalty=repetition_penalty,
    )
    return tokenizer.decode(out[0], skip_special_tokens=True)


print("\nSampling")
for s in [1, 2, 3, 4, 5]:
    print("SEED", s)
    print(generate_once(s))
    print("-" * 40)

print("\nRepetition penalty 2.0, seed 1")
print(generate_once(1, repetition_penalty=2.0))

for temperature in (0.1, 2.0):
    print(f"\nTemperature {temperature}, seed 1")
    print(generate_once(1, temperature=temperature))

print("\nBeam search")
start = perf_counter()
out_beam = model.generate(
    **inputs,
    max_length=50,
    num_beams=5,
    early_stopping=True,
)
elapsed = perf_counter() - start
txt_beam = tokenizer.decode(out_beam[0], skip_special_tokens=True)
print(txt_beam)
print(f"5 beams: {elapsed:.3f} s, {out_beam.shape[-1]} tokens including prompt")

for num_beams in (10, 20):
    start = perf_counter()
    out_beam = model.generate(
        **inputs,
        max_length=50,
        num_beams=num_beams,
        early_stopping=True,
    )
    elapsed = perf_counter() - start
    print(f"{num_beams} beams: {elapsed:.3f} s, {out_beam.shape[-1]} tokens including prompt")
