"""Attention: lets each token build its vector from the other tokens in the sequence.

(Chapter 3, to be written.)

TODO:
  - SelfAttention      trainable query/key/value weights, scaled dot-product
  - CausalAttention    mask out future tokens, add dropout
  - MultiHeadAttention several attention heads in parallel (used by model.py)
"""
