import torch
import torch.nn as nn
import torchtext
import numpy as np
import pandas as pd
import os, sys
import spacy
import timm
import matplotlib.pyplot as plt

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import torchtext; torchtext.disable_torchtext_deprecation_warning()
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator
from torchvision import transforms

from main import *

class VQADataset(Dataset):
    def __init__(
        self,
        data,
        root_dir,
        eng,
        vocab,
        classes_to_idx,
        max_seq_len=20,
        transform=None, 
    ):
        self.transform = transform
        self.data = data
        self.root_dir = root_dir
        self.eng = eng
        self.vocab = vocab
        self.classes_to_idx = classes_to_idx
        self.max_seq_len = max_seq_len
       
    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        img_path = os.path.join(self.root_dir, self.data[index]['image_path'])
        
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)

        question = self.data[index]['question']
        question = tokenize(self.eng, question, self.max_seq_len, self.vocab)
        question = torch.tensor(question, dtype=torch.long)

        answer = self.data[index]['answer']
        answer = self.classes_to_idx[answer]
        answer = torch.tensor(answer, dtype=torch.long)

        return img, question, answer

# if __name__ == '__main__':
#     train_dataset = VQADataset(train_data, classes_to_idx=classes_to_idx, transform=transform)
#     val_dataset = VQADataset(val_dataset, classes_to_idx=classes_to_idx, transform=transform)
#     test_dataset = VQADataset(test_dataset, classes_to_idx=classes_to_idx, transform=transform)

#     train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
#     val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
#     test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)



    