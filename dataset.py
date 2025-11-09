import torch
from torch.utils.data import Dataset

class BilingualDataset(Dataset):
    def __init__(self, dataset, source_tokenizer, target_tokenizer, source_language, target_language, max_length):
        self.dataset = dataset
        self.source_tokenizer = source_tokenizer
        self.target_tokenizer = target_tokenizer
        self.source_language = source_language
        self.target_language = target_language
        self.max_length = max_length

        self.sos_token = torch.tensor([self.target_tokenizer.token_to_id("[SOS]")], dtype=torch.long)
        self.eos_token = torch.tensor([self.target_tokenizer.token_to_id("[EOS]")], dtype=torch.long)
        self.pad_token = torch.tensor([self.target_tokenizer.token_to_id("[PAD]")], dtype=torch.long)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]["translation"]  # fixed access
        source_text = item[self.source_language]
        target_text = item[self.target_language]

        source_ids = self.source_tokenizer.encode(source_text).ids[:self.max_length]
        target_ids = self.target_tokenizer.encode(target_text).ids[:self.max_length]

        # padding
        source_ids += [self.source_tokenizer.token_to_id("[PAD]")] * (self.max_length - len(source_ids))
        target_ids += [self.target_tokenizer.token_to_id("[PAD]")] * (self.max_length - len(target_ids))

        encoder_input = torch.tensor([self.sos_token.item()] + source_ids + [self.eos_token.item()], dtype=torch.long)
        decoder_input = torch.tensor([self.sos_token.item()] + target_ids, dtype=torch.long)
        labels = torch.tensor(target_ids + [self.eos_token.item()], dtype=torch.long)

        encoder_mask = (encoder_input != self.pad_token.item()).unsqueeze(0).unsqueeze(0).int()
        decoder_mask = (decoder_input != self.pad_token.item()).unsqueeze(0).unsqueeze(0).int() & causal_mask(len(decoder_input))

        return {
            'encoder_input': encoder_input,
            'decoder_input': decoder_input,
            'labels': labels,
            'encoder_mask': encoder_mask,
            'decoder_mask': decoder_mask,
            'source_text': source_text,
            'target_text': target_text
        }

def causal_mask(size):
    mask = torch.tril(torch.ones(1, size, size), diagonal=0).int()
    return mask == 0
