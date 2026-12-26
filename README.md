# GPT-DEV

A small character-level GPT in PyTorch, trained on Shakespeare. I built it in early 2024 to learn how transformers work, by following Andrej Karpathy's [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY).

The design and most of the code come from that tutorial and its [companion repository](https://github.com/karpathy/ng-video-lecture). This is a learning project, not original research.

## What's here

- `GPT_DEV.ipynb`: my working notes. It goes from a bigram model to a single head of self-attention, and shows why masked matrix multiplication works as a weighted average of earlier tokens.
- `bigram.py`: the full model, with multi-head self-attention, feed-forward layers, residual connections, layer normalization and dropout.
- `input.txt`: the Tiny Shakespeare dataset, about 1.1 million characters, from Karpathy's [char-rnn](https://github.com/karpathy/char-rnn).

## Run it

```sh
pip install torch numpy
python bigram.py
```

The script trains the model, prints the training and validation loss every 500 steps, then generates 500 characters of text. The default settings are 6 layers, 6 heads, 384 embedding dimensions and a context of 256 characters.

It uses an NVIDIA GPU if there is one, and otherwise the CPU. On a CPU, lower `n_layer`, `n_head`, `n_embd`, `block_size` and `batch_size` first, because the defaults are slow.

## Credits

- Andrej Karpathy, for the tutorial, the code it is based on, and the dataset
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017), for the transformer architecture and the diagram below

![Transformer architecture, from Attention Is All You Need](assets/asset1.png)
