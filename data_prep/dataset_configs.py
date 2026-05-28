import json
from torch.utils.data import Dataset
import torch

class PromptDataset(Dataset):
    def __init__(self, json_path):
        with open(json_path, 'r') as f:
            data = json.load(f)
        self.prompts = data.get("prompt", data.get("instructions"))
    
    def __len__(self):
        return len(self.prompts)
    
    def __getitem__(self, idx):
        prompt = self.prompts[idx]
        return prompt
    
class PromptIDSDataset(Dataset):
    def __init__(self, json_path):
        with open(json_path, 'r') as f:
            data = json.load(f)
        self.prompt_ids = data["prompt_ids"]

    def __len__(self):
        return len(self.prompt_ids)

    def __getitem__(self, idx):
        input_ids = self.prompt_ids[idx]
        return torch.tensor(input_ids, dtype=torch.long)

class GPTPromptDataset(Dataset):
    def __init__(self, json_path):
        with open(json_path, 'r') as f:
            data = json.load(f)
        self.prompts = [
            example.get("prompt", example.get("instruction", ""))
            for example in data
            if "prompt" in example or "instruction" in example
        ]
        
    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        return self.prompts[idx]

class GenerationDataset(Dataset):
    def __init__(self, generations):
        self.generations = generations

    def __len__(self):
        return len(self.generations)

    def __getitem__(self, idx):
        return self.generations[idx]
