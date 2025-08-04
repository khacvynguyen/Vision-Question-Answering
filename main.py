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

from dataset.dataset import *
from models.vqa_model import *
from trainer import *

def read_dataset(dataset_path):
    data = []

    with open(dataset_path, 'r') as file:
        lines = file.readlines()
        for line in lines:
            temp = line.split('\t')
            qa = temp[1].split('?')
            if len(qa) == 3:
                answer = qa[2].strip()
            else:
                answer = qa[1].strip()

            data_sample = {
                'image_path': temp[0][:-2],
                'question': qa[0] + '?',
                'answer': answer,
            }

            data.append(data_sample)

    return data

def get_tokens(eng, data_iter):
    for sample in data_iter:
        question = sample['question']

        yield [token.text for token in eng.tokenizer(question)]

def tokenize(eng, question, max_seq_len, vocab):
    tokens = [token.text for token in eng.tokenizer(question)]
    sequence = [vocab[token] for token in tokens]
    if len(sequence) < max_seq_len:
        sequence += [vocab['<pad>']] *  (max_seq_len - len(sequence))
    else:
        sequence = sequence[:max_seq_len]
    
    return sequence

if __name__ == '__main__':
    # Read dataset
    train_set_path = './data/vaq2.0.TrainImages.txt'
    val_set_path = './data/vaq2.0.DevImages.txt'
    test_set_path = './data/vaq2.0.TestImages.txt'

    train_data = read_dataset(train_set_path)
    val_data = read_dataset(val_set_path)
    test_data = read_dataset(test_set_path)

    # Data preprocess
    eng = spacy.load("en_core_web_sm")

    vocab = build_vocab_from_iterator(
        get_tokens(eng, train_data),
        min_freq=2,
        specials= ['<pad>', '<sos>', '<eos>', '<unk>'],
        special_first=True,
    )
    vocab.set_default_index(vocab['<unk>'])

    classes = set([sample['answer'] for sample in train_data])
    classes_to_idx = {
        cls_name: idx for idx, cls_name in enumerate(classes)
    }

    idx_to_classes = {
        idx: cls_name for idx, cls_name in enumerate(classes)
    }

    # Data loader
    transform = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.485, 0.456, 0.406),
                (0.229, 0.224, 0.225),
        ),
    ])

    root_dir = './data/val2014-resised'

    train_dataset = VQADataset(train_data, root_dir, eng, vocab, classes_to_idx, transform=transform)
    val_dataset = VQADataset(val_data, root_dir, eng, vocab, classes_to_idx, transform=transform)
    test_dataset = VQADataset(test_data, root_dir, eng, vocab, classes_to_idx, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    # Init model
    n_classes = len(classes)
    img_model_name = 'resnet50'
    hidden_size = 512
    n_layers = 2
    embedding_dim = 64
    dropout_prob = 0.2
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = VQAModel(
        n_classes=n_classes,
        vocab=vocab,
        img_model_name=img_model_name,
        embedding_dim=embedding_dim,
        n_layers=n_layers,
        hidden_size=hidden_size,
        dropout_prob=dropout_prob,
    ).to(device)

    lr = 1e-2
    epochs = 50

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=epochs*0.6,
        gamma=0.1,
    )

    train_losses, val_losses, train_accs, val_accs = fit(model, train_loader, val_loader, test_loader, criterion, optimizer, scheduler, epochs, device)
    # import pdb;pdb.set_trace()

    

