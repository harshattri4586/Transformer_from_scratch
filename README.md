# Transformer from Scratch (PyTorch)

An encoder-decoder Transformer built from the ground up in PyTorch, following the architecture in [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017). It uses only basic `torch` / `torch.nn` building blocks (`nn.Linear`, `nn.Embedding`, `nn.Dropout`, `nn.Parameter`); attention, layer normalisation, positional encoding and the encoder/decoder stacks are written by hand in `model.py`.

## What is implemented

| Component | Class in `model.py` |
|-----------|---------------------|
| Token embedding, scaled by √d_model | `InputEmbeddings` |
| Sinusoidal positional encoding | `PositionalEncoding` |
| Layer normalisation (learnable scale and bias) | `LayerNormalization` |
| Position-wise feed-forward network | `FeedForwardBlock` |
| Multi-head scaled dot-product attention (with masking) | `MultiHeadAttentionBlock` |
| Residual connection around each sub-layer | `ResidualConnection` |
| Encoder stack (self-attention + feed-forward) | `EncoderBlock`, `Encoder` |
| Decoder stack (masked self-attention + cross-attention + feed-forward) | `DecoderBlock`, `Decoder` |
| Final linear projection to the vocabulary | `ProjectionLayer` |
| Full model with `encode`, `decode`, `project` | `Transformer` |
| Builds the whole model from a few hyper-parameters | `build_transformer` |

`MultiHeadAttentionBlock` stores the attention weights of its last forward pass in `self.attention_scores` (shape `batch × heads × query_len × key_len`), so attention maps can be plotted or analysed afterwards.

## Default hyper-parameters

The defaults of `build_transformer` match the base model in the paper:

| Parameter | Default |
|-----------|---------|
| `d_model` (embedding size) | 512 |
| `N` (encoder and decoder layers) | 6 |
| `h` (attention heads) | 8 |
| `d_ff` (feed-forward size) | 2048 |
| `dropout` | 0.1 |

## Usage

```python
import torch
from model import build_transformer

model = build_transformer(
    src_vocab_size=1000, target_vocab_size=1000,
    src_seq_len=64, target_seq_len=64,
    d_model=64, N=2, h=4, d_ff=128,        # small config for quick experiments
)

src = torch.randint(1, 1000, (2, 64))      # (batch, src_seq_len) token ids
tgt = torch.randint(1, 1000, (2, 64))      # (batch, target_seq_len) token ids
src_mask = torch.ones(2, 1, 1, 64, dtype=torch.bool)                     # 1 = may attend, 0 = masked (padding)
tgt_mask = torch.tril(torch.ones(1, 64, 64, dtype=torch.bool)).unsqueeze(0)  # causal mask for the decoder

encoder_output = model.encode(src, src_mask)
decoder_output = model.decode(encoder_output, src_mask, tgt, tgt_mask)
logits = model.project(decoder_output)     # (batch, target_seq_len, target_vocab_size)
```

Masks are boolean (or 0/1) tensors that broadcast against the attention scores; positions where the mask is 0 are blocked.

## Sanity check

`sanity_check.py` trains a small model (2 layers, `d_model=64`, 4 heads) to copy random sequences of length 8:

```bash
pip install torch
python sanity_check.py
```

In a run on CPU the loss fell from about 3.6 to below 0.05 within 400 steps, which confirms that the attention, masking and gradients work end to end.

## Status

- Done: the model architecture (`model.py`) and the copy-task sanity check.
- Not included yet: a tokenizer, a real dataset, a training and evaluation script, and results on a real task.

## Reference

Vaswani et al., *Attention Is All You Need*, NeurIPS 2017. https://arxiv.org/abs/1706.03762
