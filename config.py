import torch
from pathlib import Path

def get_config():
    return {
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
        "model_filename": "transformer_epoch_",  # added filename
        "preload": None
    }

def get_weights_file_path(config, epoch):
    Path(config['model_folder']).mkdir(parents=True, exist_ok=True)
    return f"{config['model_folder']}/{config['model_filename']}{epoch}.pth"
