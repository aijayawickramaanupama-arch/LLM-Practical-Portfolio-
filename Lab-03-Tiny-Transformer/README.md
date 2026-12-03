# Lab 03 — Building a Tiny Transformer from Scratch

## Objective

Implement a character-level decoder-style Transformer (`TinyTransformer`) from first principles in PyTorch to understand tokenization, positional/token embeddings, causal self-attention, autoregressive training, and text generation.

## Implementation Summary

1. **Toy Corpus Prototype:**
   - Built a character-level vocabulary (`stoi` / `itos`) on a small sample text (`block_size=32`) and implemented `TinyTransformer(vocab_size, block_size, embed_dim=32, num_heads=4)` trained with `AdamW` for 1,000 steps.
2. **Scaling to TinyStories:**
   - Loaded `roneneldan/TinyStories` (`train[:1000]` + validation split) with `block_size=64` and `batch_size=32`.
   - Tracked training and validation loss curves and computed validation perplexity (`math.exp(val_loss)`).
3. **Checkpointing & Interactive Inference:**
   - Saved model weights and character vocabulary to `tiny_transformer.pt`.
   - Built a `gradio` chat interface (`chat_with_transformer`) for interactive autoregressive text generation.

## Contents

- `notebooks/labsheet03.ipynb` — PyTorch implementation, TinyStories training, evaluation, and Gradio UI.
- `notebooks/tiny_transformer (1).pt` — Saved trained model checkpoint.
- `results/` — Training loss plots, generation outputs, and Gradio interface screenshots.
