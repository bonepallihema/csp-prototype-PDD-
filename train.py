import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torchvision import models
import matplotlib.pyplot as plt
import numpy as np
import os
import zipfile
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from tqdm import tqdm
import pandas as pd

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🚀 Using device: {device}")

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Configuration (num_classes will be auto-detected)
CONFIG = {
    "img_height": 224,
    "img_width": 224,
    "batch_size": 32,
    "epochs": 30,
    "learning_rate": 0.001,
    "num_workers": 2
}

# Extract dataset if it's in zip format
def extract_dataset(zip_path, extract_to='dataset'):
    """Extract the dataset from zip file"""
    if not os.path.exists(extract_to):
        print("📦 Extracting dataset...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        print("✅ Dataset extracted successfully!")
    return extract_to

# Create data transforms
def create_transforms():
    """Create training and validation transforms"""
    
    # Training transforms with augmentation
    train_transform = transforms.Compose([
        transforms.Resize((CONFIG['img_height'], CONFIG['img_width'])),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.2, 0.2), scale=(0.8, 1.2)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Validation transforms (no augmentation)
    val_transform = transforms.Compose([
        transforms.Resize((CONFIG['img_height'], CONFIG['img_width'])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

# Create the model
def create_model(num_classes):
    """Create EfficientNet model with transfer learning"""
    
    # Load pre-trained EfficientNet
    model = models.efficientnet_b0(pretrained=True)
    
    # Freeze all layers initially
    for param in model.parameters():
        param.requires_grad = False
    
    # Replace the classifier
    num_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(num_features, 512),
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(512),
        nn.Dropout(p=0.3),
        nn.Linear(512, 256),
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(256),
        nn.Dropout(p=0.2),
        nn.Linear(256, num_classes)
    )
    
    return model.to(device)

# Calculate accuracy
def calculate_accuracy(outputs, targets):
    """Calculate accuracy for multi-class classification"""
    _, predicted = torch.max(outputs.data, 1)
    correct = (predicted == targets).sum().item()
    total = targets.size(0)
    return correct / total

# Training function
def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, epochs):
    """Train the model"""
    
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    best_val_acc = 0.0
    best_model_state = None
    
    for epoch in range(epochs):
        print(f'\nEpoch {epoch+1}/{epochs}')
        print('-' * 50)
        
        # Training phase
        model.train()
        running_loss = 0.0
        running_corrects = 0
        total_samples = 0
        
        train_bar = tqdm(train_loader, desc=f'Training Epoch {epoch+1}')
        for batch_idx, (inputs, targets) in enumerate(train_bar):
            inputs, targets = inputs.to(device), targets.to(device)
            
            # Zero the parameter gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            # Backward pass and optimize
            loss.backward()
            optimizer.step()
            
            # Statistics
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(torch.argmax(outputs, 1) == targets)
            total_samples += inputs.size(0)
            
            # Update progress bar
            train_bar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{calculate_accuracy(outputs, targets):.4f}'
            })
        
        epoch_train_loss = running_loss / total_samples
        epoch_train_acc = running_corrects.double() / total_samples
        
        # Validation phase
        model.eval()
        val_running_loss = 0.0
        val_running_corrects = 0
        val_total_samples = 0
        
        val_bar = tqdm(val_loader, desc=f'Validation Epoch {epoch+1}')
        with torch.no_grad():
            for inputs, targets in val_bar:
                inputs, targets = inputs.to(device), targets.to(device)
                
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                
                val_running_loss += loss.item() * inputs.size(0)
                val_running_corrects += torch.sum(torch.argmax(outputs, 1) == targets)
                val_total_samples += inputs.size(0)
                
                val_bar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{calculate_accuracy(outputs, targets):.4f}'
                })
        
        epoch_val_loss = val_running_loss / val_total_samples
        epoch_val_acc = val_running_corrects.double() / val_total_samples
        
        # Update learning rate
        scheduler.step(epoch_val_loss)
        
        # Print statistics
        print(f'Train Loss: {epoch_train_loss:.4f}, Train Acc: {epoch_train_acc:.4f}')
        print(f'Val Loss: {epoch_val_loss:.4f}, Val Acc: {epoch_val_acc:.4f}')
        
        # Save best model
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            best_model_state = model.state_dict().copy()
            torch.save(best_model_state, 'best_plant_disease_model.pth')
            print(f'✅ New best model saved with Val Acc: {best_val_acc:.4f}')
        
        # Store metrics
        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)
        train_accs.append(epoch_train_acc.cpu().numpy())
        val_accs.append(epoch_val_acc.cpu().numpy())
    
    # Load best model for return
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    history = {
        'train_loss': train_losses,
        'val_loss': val_losses,
        'train_acc': train_accs,
        'val_acc': val_accs
    }
    
    return model, history

# Fine-tuning function
def fine_tune_model(model, train_loader, val_loader, criterion, epochs=10):
    """Fine-tune the model by unfreezing layers"""
    
    print("\n🔧 Starting Fine-tuning...")
    
    # Unfreeze all layers
    for param in model.parameters():
        param.requires_grad = True
    
    # Use a lower learning rate for fine-tuning
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['learning_rate']/10, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.2, patience=3)
    
    model, history_fine = train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, epochs)
    
    return model, history_fine

# Plot training history
def plot_training_history(history, history_fine=None):
    """Plot training and validation metrics"""
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss
    axes[0].plot(history['train_loss'], label='Training Loss', color='blue')
    axes[0].plot(history['val_loss'], label='Validation Loss', color='orange')
    
    if history_fine:
        fine_start = len(history['train_loss'])
        fine_epochs = list(range(fine_start, fine_start + len(history_fine['train_loss'])))
        axes[0].plot(fine_epochs, history_fine['train_loss'], label='Fine-tune Train Loss', color='blue', linestyle='--')
        axes[0].plot(fine_epochs, history_fine['val_loss'], label='Fine-tune Val Loss', color='orange', linestyle='--')
    
    axes[0].set_title('Model Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # Accuracy
    axes[1].plot(history['train_acc'], label='Training Accuracy', color='blue')
    axes[1].plot(history['val_acc'], label='Validation Accuracy', color='orange')
    
    if history_fine:
        axes[1].plot(fine_epochs, history_fine['train_acc'], label='Fine-tune Train Acc', color='blue', linestyle='--')
        axes[1].plot(fine_epochs, history_fine['val_acc'], label='Fine-tune Val Acc', color='orange', linestyle='--')
    
    axes[1].set_title('Model Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history_pytorch.png', dpi=300, bbox_inches='tight')
    plt.show()

# Evaluate model
def evaluate_model(model, val_loader, class_names):
    """Comprehensive model evaluation"""
    
    model.eval()
    all_predictions = []
    all_targets = []
    all_probabilities = []
    
    with torch.no_grad():
        for inputs, targets in tqdm(val_loader, desc='Evaluating'):
            inputs, targets = inputs.to(device), targets.to(device)
            
            outputs = model(inputs)
            probabilities = torch.softmax(outputs, dim=1)
            _, predictions = torch.max(outputs, 1)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
    
    # Classification report
    print("\n📈 Classification Report:")
    print(classification_report(all_targets, all_predictions, target_names=class_names))
    
    # Confusion matrix
    cm = confusion_matrix(all_targets, all_predictions)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix - PyTorch')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('confusion_matrix_pytorch.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return all_predictions, all_targets, all_probabilities

# Main training function
def main():
    print("🚀 Starting Plant Disease Detection Model Training (PyTorch)...")
    
    # Step 1: Extract dataset (if zipped)
    # 🔥 REPLACE THIS WITH YOUR ACTUAL ZIP FILE PATH 🔥
    zip_path = 'plant_disease_dataset.zip'  # Change this to your actual file path
    
    dataset_dir = extract_dataset(zip_path)
    
    # Find the actual data directory
    for root, dirs, files in os.walk(dataset_dir):
        if any('Apple' in dir for dir in dirs) or any('Corn' in dir for dir in dirs):
            data_dir = root
            break
    else:
        data_dir = dataset_dir
    
    print(f"📁 Using data directory: {data_dir}")
    
    # Step 2: Create datasets and data loaders
    print("🔄 Creating datasets and data loaders...")
    train_transform, val_transform = create_transforms()
    
    # Load full dataset
    full_dataset = datasets.ImageFolder(root=data_dir, transform=train_transform)
    
    # Auto-detect number of classes
    num_classes = len(full_dataset.classes)
    CONFIG['num_classes'] = num_classes  # Update config with actual number of classes
    
    print(f"🎯 Auto-detected number of classes: {num_classes}")
    print(f"📊 Class names: {full_dataset.classes}")
    print(f"📊 Class indices: {full_dataset.class_to_idx}")
    
    # Split dataset
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    # Apply val transform to validation set
    val_dataset.dataset.transform = val_transform
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=CONFIG['batch_size'], 
        shuffle=True, 
        num_workers=CONFIG['num_workers'],
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=CONFIG['batch_size'], 
        shuffle=False, 
        num_workers=CONFIG['num_workers'],
        pin_memory=True
    )
    
    # Print dataset info
    print(f"📊 Total samples: {len(full_dataset)}")
    print(f"📊 Training samples: {len(train_dataset)}")
    print(f"📊 Validation samples: {len(val_dataset)}")
    
    # Step 3: Create model with correct number of classes
    print("🧠 Creating model...")
    model = create_model(num_classes)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"📊 Total parameters: {total_params:,}")
    print(f"📊 Trainable parameters: {trainable_params:,}")
    
    # Step 4: Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.2, patience=5)
    
    # Step 5: Initial training (frozen backbone)
    print("🎯 Starting initial training...")
    model, history = train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, CONFIG['epochs'])
    
    # Step 6: Fine-tuning
    model, history_fine = fine_tune_model(model, train_loader, val_loader, criterion, epochs=10)
    
    # Step 7: Save final model
    torch.save({
        'model_state_dict': model.state_dict(),
        'class_to_idx': full_dataset.class_to_idx,
        'classes': full_dataset.classes,
        'num_classes': num_classes,
        'config': CONFIG
    }, 'final_plant_disease_model.pth')
    print("💾 Final model saved as 'final_plant_disease_model.pth'")
    
    # Step 8: Evaluate model
    print("📊 Evaluating model...")
    class_names = full_dataset.classes
    predictions, targets, probabilities = evaluate_model(model, val_loader, class_names)
    
    # Step 9: Plot training history
    plot_training_history(history, history_fine)
    
    # Calculate final accuracy
    final_accuracy = (np.array(predictions) == np.array(targets)).mean()
    print(f"✅ Final Validation Accuracy: {final_accuracy:.4f}")
    
    print("\n🎉 Training completed successfully!")
    print("📁 Generated files:")
    print("   - best_plant_disease_model.pth (Best model during training)")
    print("   - final_plant_disease_model.pth (Final trained model with metadata)")
    print("   - training_history_pytorch.png (Training metrics plot)")
    print("   - confusion_matrix_pytorch.png (Confusion matrix)")

if __name__ == "__main__":
    main()