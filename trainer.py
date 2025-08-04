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

def evaluate(model, val_loader, criterion, device):
    model.eval()
    correct = 0
    total = 0
    losses = []

    with torch.no_grad():
        for imgs, questions, answers in val_loader:
            imgs, questions, answers = imgs.to(device), questions.to(device), answers.to(device)
            with torch.no_grad():
                outputs = model(imgs, questions)
                loss = criterion(outputs, answers)
                _, predicted = torch.max(outputs.data, 1)
                total += answers.size(0)
                correct += (predicted==answers).sum().item()

                losses.append(loss.item())
        
    val_loss = sum(losses) / len(losses)
    val_acc = correct / total

    return val_loss, val_acc

def fit(model, train_loader, val_loader, test_loader, criterion, optimizer, scheduler, epochs, device):
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    best_score = 0
    best_model = None

    for epoch in range(epochs):
        batch_train_losses = []
        train_correct = 0
        train_total = 0
        
        model.train()
        for imgs, questions, answers in train_loader:
            imgs, questions, answers = imgs.to(device), questions.to(device), answers.to(device)

            optimizer.zero_grad()

            # Forward
            outputs = model(imgs, questions)
            loss = criterion(outputs, answers)
            _, predicted = torch.max(outputs.data, 1)
            train_total += answers.size(0)
            train_correct += (predicted==answers).sum().item()
            import pdb;pdb.set_trace()


            # Backward
            loss.backward()
            optimizer.step()

            batch_train_losses.append(loss.item())

        train_loss = sum(batch_train_losses) / len(batch_train_losses)
        train_losses.append(train_loss)

        train_acc = train_correct / train_total
        train_accs.append(train_acc)

        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print(f"Epoch {epoch + 1}: \tTrain loss: {train_loss:.4f}\tTrain acc:{train_acc:.4f}\tVal loss:{val_loss:.4f}\tVal acc:{val_acc:.4f}")

        scheduler.step()

        if train_acc > best_score:
            best_score = train_acc
            best_model = model
        
        torch.save(model.state_dict(), f'./weights/base/last_{train_acc}.pth')
    
    torch.save(best_model.state_dict(), f'./weights/base/best_{best_score}.pth')

    return train_losses, val_losses, train_accs, val_accs

