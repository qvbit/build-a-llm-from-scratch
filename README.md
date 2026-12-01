# Build a Large Language Model (From Scratch)

The core ideas from Sebastian Raschka's book, kept short.

```
src/build_a_llm_from_scratch/   reusable code, one module per concept
  tokenizer.py     ch2    text <-> token IDs (simple tokenizer, GPT-2 BPE)
  data.py          ch2    sliding-window (input, target) pairs, DataLoader
  embeddings.py    ch2    token + positional embeddings
  attention.py     ch3    self-attention, causal and multi-head attention
  model.py         ch4    GPT architecture (transformer blocks, GPTModel)
  generate.py      ch4-5  text generation (greedy, temperature, top-k)
  train.py         ch5    loss and pretraining loop
  pretrained.py    ch5    loading OpenAI's GPT-2 weights
  classify.py      ch6    classification fine-tuning (spam)
  instruct.py      ch7    instruction fine-tuning
chapters/                       one short script per chapter that runs the pieces
  ch02_text_data.py ... ch07_instruction.py
```

To refresh a chapter, read its script in `chapters/`. Its docstring summarises
the chapter and says which modules do what. Then run it:

```bash
uv run python chapters/ch02_text_data.py
```
