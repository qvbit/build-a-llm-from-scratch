"""Tokenizers: text <-> token IDs.

A tokenizer has two methods: encode (text -> IDs) and decode (IDs -> text).
The vocabulary is a dict mapping each unique token to an integer ID.

Special tokens:
    <|endoftext|>  separates unrelated documents. GPT uses only this one, and
                   also uses it for padding.
    <|unk|>        stands in for words that aren't in the vocabulary.
"""

import re

import tiktoken


class SimpleTokenizer:
    """Word-level tokenizer, for understanding only.

    Its weakness: any word not seen in training becomes <|unk|>, so that
    information is lost. BPE (below) fixes this.
    """

    SPLIT = r'([,.:;?_!"()\']|--|\s)'  # split on punctuation and whitespace

    def __init__(self, training_text: str):
        tokens = sorted(set(self._split(training_text)))
        tokens += ["<|endoftext|>", "<|unk|>"]
        self.str_to_int = {tok: i for i, tok in enumerate(tokens)}
        self.int_to_str = {i: tok for tok, i in self.str_to_int.items()}

    def _split(self, text: str) -> list[str]:
        return [t.strip() for t in re.split(self.SPLIT, text) if t.strip()]

    def encode(self, text: str) -> list[int]:
        unk = self.str_to_int["<|unk|>"]
        return [self.str_to_int.get(t, unk) for t in self._split(text)]

    def decode(self, ids: list[int]) -> str:
        text = " ".join(self.int_to_str[i] for i in ids)
        return re.sub(r'\s+([,.:;?!"()\'])', r"\1", text)  # "word ." -> "word."


# Byte pair encoding (BPE) is the tokenizer GPT-2 and GPT-3 use. Training starts
# with single characters and repeatedly merges the most frequent adjacent pair
# into a new token ("d" + "e" -> "de"). An unknown word is split into known
# subwords, or single characters if needed, so it never needs <|unk|>:
#     "Akwirw ier" -> "Ak" "w" "ir" "w" " " "ier"
# GPT-2's vocabulary has 50,257 tokens, and <|endoftext|> is the last one (50256).

GPT2_VOCAB_SIZE = 50_257


def get_tokenizer() -> tiktoken.Encoding:
    """The GPT-2 BPE tokenizer. Same encode/decode interface as SimpleTokenizer."""
    return tiktoken.get_encoding("gpt2")
