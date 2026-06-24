# Transformer (V1)

A minimal, decoder-only transformer in PyTorch. Each component lives in its
own file so the architecture is easy to read end-to-end.

## Layout

| File | What it contains |
| --- | --- |
| `config.py` | `TransformerConfig` dataclass with all hyperparameters. |
| `positional_embedding.py` | Learned positional embeddings (GPT-2 / BERT style). |
| `attention.py` | Standard multi-head scaled dot-product self-attention. |
| `mlp.py` | Two-layer position-wise feed-forward network (GELU). |
| `transformer_block.py` | One pre-norm block: attention + MLP + residuals. |
| `transformer.py` | Full model: embeddings → N blocks → LM head (weight-tied). |
| `example.py` | Tiny forward + generate sanity check. |

## Architecture notes

- **Pre-norm** residual structure (`x = x + sublayer(LN(x))`), which trains
  more stably than the original post-norm variant.
- **Causal mask** is built in `Transformer.forward`, so the model is a
  decoder-only LM. An optional `attention_mask` handles padding.
- **Weight tying** between the input token embedding and the output LM head.

## Install & run

```bash
pip install -r model/requirements.txt
python -m model.example
```
