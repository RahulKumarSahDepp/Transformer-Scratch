# ✨ Transformer-Scratch: English-to-German NMT

## Overview 🚀

**Transformer-Scratch** is a fully custom implementation of the **Transformer** model architecture, built from the ground up using **PyTorch**. This project focuses on the **English-to-German** Neural Machine Translation (NMT) task, leveraging the **Opus Books** dataset.

It serves as an excellent educational tool for deeply understanding the internal mechanics of a modern attention-based NMT system, including:

* Data preprocessing and custom tokenization
* Full encoder-decoder architecture with Multi-Head Attention
* Positional Encoding
* The complete training loop with masking and backpropagation

---

## Key Features 💡

| Feature | Description |
| :--- | :--- |
| **Custom Transformer** | Full **Encoder-Decoder** model implemented in PyTorch. |
| **Multi-Head Attention** | Implementation of the core attention mechanism. |
| **Positional Encoding** | Sinusoidal encoding to maintain sequence order. |
| **Custom Tokenizers** | Uses the `tokenizers` library (BPE-based) for both English (en) and German (de). |
| **Advanced Loss** | Cross-entropy loss function with **Label Smoothing**. |
| **Masking** | Correct application of **padding masks** and **causal (look-ahead) masks**. |
| **Monitoring** | Integrated with **TensorBoard** for real-time visualization of training metrics. |
| **Checkpointing** | Save and load model checkpoints to resume training. |

---

## Installation ⚙️

Clone the repository to get started:

```bash
git clone <your-repo-url>
cd Transformer-Scratch

Clone the repository:
```
```
Project Folder Structure
Transformer-Scratch/
│
├── model.py          # Transformer model definition (Encoder, Decoder, Attention, Embedding, etc.)
├── dataset.py        # PyTorch Dataset wrapper for bilingual data with masks and padding
├── train.py          # Training script: data loading, training loop, checkpointing
├── config.py         # Configuration file with hyperparameters and paths
├── tokenizers/       # Folder to store generated tokenizers
├── models/           # Folder where model checkpoints will be saved
└── README.md         # Project documentation
```
Configuration

All hyperparameters and paths are defined in config.py
```
config = {
    "source_language": "en",
    "target_language": "de",
    "tokenizer_path": "./tokenizers/{language}_tokenizer.json",
    "vocab_size": 8000,
    "min_frequency": 2,
    "tokenizer_batch_size": 1000,
    "max_length": 128,
    "batch_size": 32,
    "d_model": 512,
    "nhead": 8,
    "num_encoder_layers": 3,
    "num_decoder_layers": 3,
    "dim_feedforward": 2048,
    "dropout": 0.1,
    "learning_rate": 1e-4,
    "num_epochs": 10,
    "device": "cpu",
    "model_folder": "./models",
    "preload": None
}

```

## Run 
```
python train.py
```
