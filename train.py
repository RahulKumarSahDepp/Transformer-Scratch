import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import warnings

from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace

from model import build_transformer
from dataset import BilingualDataset, causal_mask
from config import get_config, get_weights_file_path

from torch.utils.tensorboard import SummaryWriter


def greedy_decode(model, src, src_mask, max_len, start_symbol, device):
    """
    Greedily decodes a sequence from the model given the source input
    """
    src = src.to(device)
    src_mask = src_mask.to(device)

    memory = model.encoder(model.positional_encoding(model.src_embedding(src)), src_mask)
    ys = torch.ones(1, 1).fill_(start_symbol).type(torch.long).to(device)

    for i in range(max_len - 1):
        tgt_mask = (causal_mask(ys.size(1)).type(torch.bool)).to(device)

        out = model.decoder(model.positional_encoding(model.tgt_embedding(ys)), memory, src_mask, tgt_mask)
        out = model.projection(out[:, -1])
        _, next_word = torch.max(out, dim=1)
        next_word = next_word.item()

        ys = torch.cat([ys, torch.ones(1, 1).type_as(src.data).fill_(next_word)], dim=1)
        if next_word == start_symbol:
            break

    return ys

#-----------------------------
# Validation function
#-----------------------------
def validate_model(model, val_loader, loss_fn, device):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for batch in val_loader:
            encoder_input = batch['encoder_input'].to(device)
            decoder_input = batch['decoder_input'].to(device)
            labels = batch['labels'].to(device)
            encoder_mask = batch['encoder_mask'].to(device)
            decoder_mask = batch['decoder_mask'].to(device)

            output = model(
                src=encoder_input,
                tgt=decoder_input,
                src_mask=None,
                tgt_mask=causal_mask(decoder_input.size(1)).to(device)
            )

            output = output.reshape(-1, output.shape[-1])
            labels = labels.reshape(-1)

            loss = loss_fn(output, labels)
            total_loss += loss.item()

    avg_loss = total_loss / len(val_loader)
    return avg_loss

# -----------------------------
# Tokenizer: Build or Load
# -----------------------------
def get_or_build_tokenizer(config, dataset, language):
    """
    Creates a tokenizer for the given language if it doesn't exist, otherwise loads it.
    """
    tokenizer_path = Path(config['tokenizer_path'].format(language=language))
    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure folder exists

    if not tokenizer_path.exists():
        # Initialize WordLevel tokenizer
        tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()

        trainer = WordLevelTrainer(
            vocab_size=config['vocab_size'],
            min_frequency=config['min_frequency'],
            special_tokens=["[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]", "[SOS]", "[EOS]"]
        )

        # Iterator over dataset sentences
        def batch_iterator():
            translations = dataset['translation']
            for start_idx in range(0, len(translations), config['tokenizer_batch_size']):
                batch = translations[start_idx:start_idx + config['tokenizer_batch_size']]
                yield [item[language] for item in batch]

        tokenizer.train_from_iterator(batch_iterator(), trainer=trainer)
        tokenizer.save(str(tokenizer_path))
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))

    return tokenizer


# -----------------------------
# Prepare Datasets
# -----------------------------
def get_datasets(config):
    """
    Loads dataset, builds tokenizers, and prepares training & validation dataloaders
    """
    # Load dataset from HuggingFace Datasets
    dataset_raw = load_dataset('opus_books', 'de-en', split='train')

    # Build or load tokenizers
    source_tokenizer = get_or_build_tokenizer(config, dataset_raw, config['source_language'])
    target_tokenizer = get_or_build_tokenizer(config, dataset_raw, config['target_language'])

    # Split train and validation
    train_size = int(0.9 * len(dataset_raw))
    dataset_train = dataset_raw.select(range(0, train_size))
    dataset_val = dataset_raw.select(range(train_size, len(dataset_raw)))

    # Wrap in PyTorch Dataset
    train_dataset = BilingualDataset(dataset_train, source_tokenizer, target_tokenizer,
                                     config['source_language'], config['target_language'], config['max_length'])
    val_dataset = BilingualDataset(dataset_val, source_tokenizer, target_tokenizer,
                                   config['source_language'], config['target_language'], config['max_length'])

    # Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    return train_loader, val_loader, source_tokenizer, target_tokenizer


# -----------------------------
# Build Transformer Model
# -----------------------------
def get_model(config, source_tokenizer, target_tokenizer):
    """
    Initializes the Transformer model with proper dimensions
    """
    model = build_transformer(
        src_vocab_size=source_tokenizer.get_vocab_size(),
        tgt_vocab_size=target_tokenizer.get_vocab_size(),
        d_model=config['d_model'],
        num_heads=config['nhead'],
        d_ff=config['dim_feedforward'],
        num_layers=max(config['num_encoder_layers'], config['num_decoder_layers'])
    )
    return model


# -----------------------------
# Training Loop
# -----------------------------
def train_model(config):
    device = torch.device(config['device'])
    print(f"Using device: {device}")

    # Ensure model folder exists
    Path(config['model_folder']).mkdir(parents=True, exist_ok=True)

    # Load datasets and tokenizers
    train_loader, val_loader, source_tokenizer, target_tokenizer = get_datasets(config)

    # Build model and move to device
    model = get_model(config, source_tokenizer, target_tokenizer).to(device)

    # TensorBoard setup
    writer = SummaryWriter(log_dir=f"runs/transformer_{config['source_language']}_{config['target_language']}")

    # Optimizer and loss
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'], eps=1e-9)
    loss_fn = nn.CrossEntropyLoss(ignore_index=target_tokenizer.token_to_id("[PAD]"),
                                  label_smoothing=0.1).to(device)

    # Preload weights if specified
    initial_epoch = 0
    if config['preload'] is not None:
        weights_path = get_weights_file_path(config, config['preload'])
        model.load_state_dict(torch.load(weights_path, map_location=device))
        optimizer.load_state_dict(torch.load(weights_path.replace('.pth', '_optimizer.pth'), map_location=device))
        initial_epoch = config['preload'] + 1
        print(f"Preloaded weights from {weights_path}, starting from epoch {initial_epoch}")

    # Main training loop
    for epoch in range(initial_epoch, config['num_epochs']):
        model.train()
        total_loss = 0

        for batch_idx, batch in enumerate(train_loader):
            encoder_input = batch['encoder_input'].to(device)
            decoder_input = batch['decoder_input'].to(device)
            labels = batch['labels'].to(device)
            encoder_mask = batch['encoder_mask'].to(device)
            decoder_mask = batch['decoder_mask'].to(device)

            optimizer.zero_grad()

            # Forward pass
            output = model(
                src=encoder_input,
                tgt=decoder_input,
                src_mask=None,
                tgt_mask=causal_mask(decoder_input.size(1)).to(device)
            )

            # Reshape for loss computation
            output = output.reshape(-1, output.shape[-1])
            labels = labels.reshape(-1)

            # Compute loss and backpropagate
            loss = loss_fn(output, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            # Log every 100 batches
            if (batch_idx + 1) % 100 == 0:
                avg_loss = total_loss / 100
                print(f"Epoch [{epoch+1}/{config['num_epochs']}], Step [{batch_idx+1}/{len(train_loader)}], Loss: {avg_loss:.4f}")
                writer.add_scalar('Training Loss', avg_loss, epoch * len(train_loader) + batch_idx)
                total_loss = 0

        # Save model checkpoint
        weights_path = get_weights_file_path(config, epoch)
        torch.save(model.state_dict(), weights_path)
        torch.save(optimizer.state_dict(), weights_path.replace('.pth', '_optimizer.pth'))
        print(f"Saved model weights to {weights_path}")


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    config = get_config()
    train_model(config)
