"""Instruction fine-tuning: teach the model to follow instructions.

(Chapter 7, to be written.)

TODO:
  - format_input            Alpaca-style prompt template
  - InstructionDataset
  - custom_collate_fn       pad each batch, set padded targets to -100 so the loss ignores them
  - evaluating responses with a larger LLM
"""
