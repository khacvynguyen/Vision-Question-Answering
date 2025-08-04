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

class VQAModel(nn.Module):
    def __init__(
            self,
            n_classes,
            vocab,
            img_model_name='resnet50',
            embedding_dim=300,
            n_layers=2,
            hidden_size=512,
            dropout_prob=0.2,
    ):
        super(VQAModel, self).__init__()
        self.image_encoder = timm.create_model(
            img_model_name,
            pretrained=True, 
            num_classes=hidden_size
        )
        self.img_fc = nn.Linear(hidden_size, 1024)
        self.embedding = nn.Embedding(len(vocab), embedding_dim)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.text_fc = nn.Linear(hidden_size*2, 1024)
        self.fc1 = nn.Linear(1024, 1000)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_prob)
        self.fc2 = nn.Linear(1000, n_classes)

    def forward(self, img, text):
        img_features = self.image_encoder(img)
        img_features = self.img_fc(img_features)
        text_emb = self.embedding(text)
        lstm_out, _ = self.lstm(text_emb)
        lstm_out = lstm_out[:, -1, :]
        lstm_out = self.text_fc(lstm_out)

        x = img_features * lstm_out
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return x

    