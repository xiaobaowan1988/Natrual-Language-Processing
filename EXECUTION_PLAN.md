# Chapter-by-Chapter Execution Plan

## Prerequisites

```bash
# Python 3.x required
python3 --version

# Install dependencies
pip install numpy matplotlib scipy

# Optional: GPU support
# pip install cupy
```

All scripts must be run **from within their chapter directory** (e.g., `cd code/ch01`) because they use `sys.path.append('..')` for relative imports.

---

## Chapter 1 — Neural Network Review

Covers: forward propagation, two-layer networks, spiral dataset classification.

```bash
cd code/ch01

# 1. Visualize the spiral dataset
python show_spiral_dataset.py

# 2. Simple forward computation
python forward_net.py

# 3. Summation operation demo
python sum.py

# 4. Two-layer network definition
python two_layer_net.py

# 5. Train on spiral dataset (standard loop)
python train.py

# 6. Train with a custom loop
python train_custom_loop.py
```

---

## Chapter 2 — Word Distributed Representations (Count-Based)

Covers: co-occurrence matrices, PPMI, SVD, word similarity.

```bash
cd code/ch02

# 1. Display the PTB (Penn Treebank) dataset
python show_ptb.py

# 2. Small-scale co-occurrence / count method
python count_method_small.py

# 3. Word similarity calculation
python similarity.py

# 4. Find most similar words
python most_similar.py

# 5. PPMI (Positive Pointwise Mutual Information)
python ppmi.py

# 6. Large-scale count method (uses PTB — downloads data on first run)
python count_method_big.py
```

---

## Chapter 3 — word2vec

Covers: CBOW and Skip-gram models (simple/unoptimized versions).

```bash
cd code/ch03

# 1. CBOW prediction example
python cbow_predict.py

# 2. Train simple CBOW model
python simple_cbow.py

# 3. Train simple Skip-gram model
python simple_skip_gram.py

# 4. Full training script
python train.py
```

---

## Chapter 4 — word2vec Speedup (Negative Sampling)

Covers: Embedding layer, negative sampling, optimized CBOW/Skip-gram.

```bash
cd code/ch04

# 1. Negative sampling layer demo
python negative_sampling_layer.py

# 2. Train optimized CBOW (saves cbow_params.pkl)
python train.py

# 3. Evaluate trained word vectors (loads cbow_params.pkl)
python eval.py

# Optional: Train with Skip-gram instead
python skip_gram.py
```

> Note: `train.py` may take a while on CPU. It produces `cbow_params.pkl` which is needed by `eval.py`.

---

## Chapter 5 — Recurrent Neural Networks (RNN)

Covers: vanilla RNN, RNN language model on PTB.

```bash
cd code/ch05

# 1. Train simple RNN language model
python train.py

# 2. Train with custom loop (shows perplexity progress)
python train_custom_loop.py
```

---

## Chapter 6 — Gated RNN (LSTM / GRU)

Covers: LSTM, gradient clipping, improved language model.

```bash
cd code/ch06

# 1. Visualize RNN gradient flow
python rnn_gradient_graph.py

# 2. Gradient clipping demo
python clip_grads.py

# 3. Train basic RNNLM
python train_rnnlm.py

# 4. Train better RNNLM with LSTM (saves Rnnlm.pkl)
python train_better_rnnlm.py

# 5. Evaluate the trained model
python eval.py
```

> Note: `train_better_rnnlm.py` trains a deeper model and may take significant time on CPU.

---

## Chapter 7 — Sequence-to-Sequence (Text Generation)

Covers: seq2seq for addition, text generation with RNN language models.

```bash
cd code/ch07

# 1. Visualize the addition dataset
python show_addition_dataset.py

# 2. Generate text with basic RNN language model
#    (requires Rnnlm.pkl from ch06)
python generate_text.py

# 3. Generate text with the better model
python generate_better_text.py

# 4. Train seq2seq on addition task
python train_seq2seq.py
```

> Note: `generate_text.py` and `generate_better_text.py` load the model trained in Chapter 6. Run ch06 training first.

---

## Chapter 8 — Attention Mechanism

Covers: attention layer, attention-based seq2seq, attention visualization.

```bash
cd code/ch08

# 1. Train attention-based seq2seq (date conversion task)
python train.py

# 2. Visualize attention weights
python visualize_attention.py
```

> Note: `train.py` saves `AttentionSeq2seq.pkl`. The visualization script loads this model.

---

## Recommended Execution Order & Dependencies

```
ch01  (standalone — no dependencies)
  |
ch02  (standalone — downloads PTB on first run)
  |
ch03  (standalone)
  |
ch04  (standalone — train.py produces cbow_params.pkl for eval.py)
  |
ch05  (standalone)
  |
ch06  (standalone — train_better_rnnlm.py produces Rnnlm.pkl)
  |
ch07  (depends on ch06/Rnnlm.pkl for text generation scripts)
  |
ch08  (standalone — train.py produces AttentionSeq2seq.pkl)
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError` | Make sure you `cd` into the chapter directory before running |
| PTB download fails | Check internet connection; dataset is fetched on first use |
| Slow training | Chapters 4, 6, 8 can be slow on CPU; consider using CuPy for GPU |
| Missing `.pkl` file | Run the corresponding `train*.py` script first |
