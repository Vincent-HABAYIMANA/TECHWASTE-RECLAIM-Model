import os
import numpy as np
import torch
import glob
from torch.utils.data import DataLoader
from torch.optim import Adam
import torchvision
from torchvision import models
from torchvision.transforms import transforms
from torchvision.models import ResNet18_Weights
import matplotlib.pyplot as plt

# Device selection
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)

# Transforms and augmentation
transformer = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.RandomResizedCrop(150, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# Data paths
train_path = r"C:\Users\HABAYIMANA Vincent\Videos\archive\modified-dataset\train"
test_path  = r"C:\Users\HABAYIMANA Vincent\Videos\archive\modified-dataset\test"

# Datasets and loaders
train_dataset = torchvision.datasets.ImageFolder(train_path, transform=transformer)
test_dataset  = torchvision.datasets.ImageFolder(test_path, transform=transformer)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader  = DataLoader(test_dataset, batch_size=16, shuffle=True)

# Class information
classes = train_dataset.classes
print(classes)
num_classes = len(classes)

# Load ResNet18 pretrained and adjust for your classes
model = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
for param in model.parameters():
    param.requires_grad = False   # Freeze all layers
model.fc = torch.nn.Linear(model.fc.in_features, num_classes)  # Replace last FC
for param in model.fc.parameters():
    param.requires_grad = True    # Unfreeze only final FC
model = model.to(device)

# Optimizer and loss
optimizer = Adam(model.fc.parameters(), lr=0.001, weight_decay=0.0005)
loss_function = torch.nn.CrossEntropyLoss()
num_epochs = 15

train_count = len(glob.glob(train_path + '/**/*.jpg', recursive=True))
test_count  = len(glob.glob(test_path + '/**/*.jpg', recursive=True))
print(train_count, test_count)

# Training loop + collect statistics for plots
best_accuracy = 0.0
from torch.optim.lr_scheduler import ReduceLROnPlateau
scheduler = ReduceLROnPlateau(optimizer, 'max', patience=4, factor=0.5)
train_acc_history = []
test_acc_history = []
train_loss_history = []

for epoch in range(num_epochs):
    model.train()
    train_accuracy = 0
    train_loss = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_function(outputs, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.cpu().item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        train_accuracy += int(torch.sum(preds == labels.data))
    train_accuracy /= train_count
    train_loss /= train_count
    train_acc_history.append(train_accuracy)
    train_loss_history.append(train_loss)

    # Validation
    model.eval()
    test_accuracy = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            test_accuracy += int(torch.sum(preds == labels.data))
    test_accuracy /= test_count
    test_acc_history.append(test_accuracy)

    print(f'Epoch: {epoch} Train Loss: {train_loss:.4f} Train Accuracy: {train_accuracy:.4f} Test Accuracy: {test_accuracy:.4f}')
    scheduler.step(test_accuracy)

    # Save best model
    if test_accuracy > best_accuracy:
        torch.save(model.state_dict(), 'best_checkpoint.model')
        best_accuracy = test_accuracy

print("Best test accuracy:", best_accuracy)

# --------- Visualization graphs -----------

# 1. Training & Test Accuracy over Epochs
plt.figure(figsize=(8,5))
plt.plot(train_acc_history, label="Train Accuracy")
plt.plot(test_acc_history, label="Test Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Train and Test Accuracy per Epoch")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("accuracy_epochs.png")
plt.close()

# 2. Training Loss over Epochs
plt.figure(figsize=(8,5))
plt.plot(train_loss_history, color='red', label="Train Loss")
plt.xlabel("Epochs")
plt.ylabel("Cross-Entropy Loss")
plt.title("Training Loss per Epoch")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("train_loss_epochs.png")
plt.close()

# 3. Class-wise Test Accuracy
# Evaluate accuracy for each class at end
class_correct = [0 for _ in range(num_classes)]
class_total = [0 for _ in range(num_classes)]
model.eval()
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        for i in range(len(labels)):
            label = labels[i]
            if preds[i] == label:
                class_correct[label] += 1
            class_total[label] += 1
classwise_acc = [class_correct[i] / class_total[i] if class_total[i] > 0 else 0 for i in range(num_classes)]
plt.figure(figsize=(8,5))
plt.bar(classes, classwise_acc, color='skyblue')
plt.xlabel("Class")
plt.ylabel("Test Accuracy")
plt.title("Test Accuracy for Each Class")
plt.tight_layout()
plt.savefig("classwise_accuracy.png")
plt.close()

print("Plots saved: accuracy_epochs.png, train_loss_epochs.png, classwise_accuracy.png")
