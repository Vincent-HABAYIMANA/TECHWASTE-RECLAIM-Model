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
print('Using device:', device)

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

classes = train_dataset.classes
print('Classes:', classes)
num_classes = len(classes)

# Plot class distributions (Bar and Pie chart)
def plot_class_distribution(dataset, name='train'):
    count_per_class = [0]*num_classes
    for _, label in dataset.samples:
        count_per_class[label] += 1

    plt.figure(figsize=(6,4))
    plt.bar(classes, count_per_class, color='skyblue')
    plt.title(f'{name.capitalize()} - Class Distribution')
    plt.xlabel('Class')
    plt.ylabel('Image Count')
    plt.tight_layout()
    plt.savefig(f'{name}_class_bar.png')
    plt.close()

    plt.figure(figsize=(5,5))
    plt.pie(count_per_class, labels=classes, autopct='%1.1f%%', colors=plt.cm.Paired.colors)
    plt.title(f'{name.capitalize()} - Class Distribution (Pie)')
    plt.tight_layout()
    plt.savefig(f'{name}_class_pie.png')
    plt.close()

plot_class_distribution(train_dataset, 'train')
plot_class_distribution(test_dataset, 'test')

# Load and modify ResNet18
model = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
for param in model.parameters():
    param.requires_grad = False
model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
for param in model.fc.parameters():
    param.requires_grad = True

model = model.to(device)

# Optimizer, loss and scheduler
optimizer = Adam(model.fc.parameters(), lr=0.001, weight_decay=0.0005)
loss_function = torch.nn.CrossEntropyLoss()
num_epochs = 15
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=4, factor=0.5)

train_count = len(glob.glob(train_path + '/**/*.jpg', recursive=True))
test_count  = len(glob.glob(test_path + '/**/*.jpg', recursive=True))
print(train_count, test_count)

# Containers for graph data
train_losses, train_accuracies, test_accuracies = [], [], []
best_accuracy = 0.0

# Training loop
for epoch in range(num_epochs):
    model.train()
    train_accuracy = 0.0
    train_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_function(outputs, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.cpu().item() * images.size(0)
        _, preds = torch.max(outputs.data, 1)
        train_accuracy += int(torch.sum(preds == labels.data))
    train_accuracy /= train_count
    train_loss /= train_count
    train_losses.append(train_loss)
    train_accuracies.append(train_accuracy)

    # Validation
    model.eval()
    test_accuracy = 0.0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs.data, 1)
            test_accuracy += int(torch.sum(preds == labels.data))
    test_accuracy /= test_count
    test_accuracies.append(test_accuracy)

    print(f'Epoch: {epoch} Train Loss: {train_loss:.4f} Train Accuracy: {train_accuracy:.4f} Test Accuracy: {test_accuracy:.4f}')
    scheduler.step(test_accuracy)

    if test_accuracy > best_accuracy:
        torch.save(model.state_dict(), 'best_checkpoint.model')
        best_accuracy = test_accuracy

print("Best test accuracy:", best_accuracy)

# Plot Training and Test Accuracy (Bar & Line Chart)
plt.figure(figsize=(10,5))
plt.bar(np.arange(num_epochs), train_accuracies, color='orange', alpha=0.5, label='Train Accuracy')
plt.bar(np.arange(num_epochs), test_accuracies, color='blue', alpha=0.5, label='Test Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Train vs Test Accuracy Over Epochs')
plt.legend()
plt.tight_layout()
plt.savefig('accuracy_bar_epoch.png')
plt.close()

plt.figure(figsize=(8,5))
plt.plot(train_accuracies, label='Train Accuracy', marker='o')
plt.plot(test_accuracies, label='Test Accuracy', marker='s')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Accuracy Over Epochs')
plt.legend()
plt.tight_layout()
plt.savefig('accuracy_line_epoch.png')
plt.close()

# Plot Training Loss (Histogram and Line Chart)
plt.figure(figsize=(8,5))
plt.hist(train_losses, bins=10, color='green', alpha=0.7)
plt.xlabel('Loss')
plt.ylabel('Frequency')
plt.title('Training Loss Distribution')
plt.tight_layout()
plt.savefig('train_loss_histogram.png')
plt.close()

plt.figure(figsize=(8,5))
plt.plot(train_losses, color='red', marker='x', label='Train Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss Over Epochs')
plt.legend()
plt.tight_layout()
plt.savefig('train_loss_line.png')
plt.close()

# You now have saved PNG graphs for class counts, loss, and accuracy!
# You can add more visualizations as needed
