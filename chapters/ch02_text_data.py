"""Chapter 2: Working with text data.

LLMs can't read text, so we turn text into vectors:

    "Hello world."
      -> tokens       ["Hello", " world", "."]         tokenizer.py
      -> token IDs    [15496, 995, 13]                  tokenizer.py
      -> (x, y) pairs  y = x shifted right by 1         data.py
      -> input embeddings  (batch, seq_len, emb_dim)    embeddings.py
      -> the GPT model (ch3, ch4)

Run: uv run python chapters/ch02_text_data.py
"""

from build_a_llm_from_scratch.data import create_dataloader, load_the_verdict
from build_a_llm_from_scratch.embeddings import GPTEmbedding
from build_a_llm_from_scratch.tokenizer import GPT2_VOCAB_SIZE, SimpleTokenizer, get_tokenizer

text = load_the_verdict()

# 1. Simple tokenizer vs BPE on words that aren't in the training text
simple = SimpleTokenizer(text)
print(simple.decode(simple.encode("Hello, do you like tea?")))  # <|unk|>, do you ...
bpe = get_tokenizer()
ids = bpe.encode("Akwirw ier")
print(ids, [bpe.decode([i]) for i in ids])  # split into known subwords

# 2. Training pairs
loader = create_dataloader(text, batch_size=8, max_length=4, stride=4, shuffle=False)
x, y = next(iter(loader))
print("x:", x[0].tolist(), " y:", y[0].tolist())  # y is x shifted by 1

# 3. Embeddings
embed = GPTEmbedding(GPT2_VOCAB_SIZE, emb_dim=256, context_length=4)
print(x.shape, "->", embed(x).shape)  # [8, 4] -> [8, 4, 256]
