import torch
import sys
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import models, transforms
import cv2
import os
import glob
from PIL import Image
import numpy as np

               
BATCH_SIZE = 16
LR = 0.001
EPOCHS = 25
MODEL_SAVE_PATH = "resnet_finetuned.pth"

                   
class ElastoDataset(Dataset):
    def __init__(self, root_dirs, transform=None):
        """
        root_dirs: dict {"TP": "path/to/TP", "Non_TP": "path/to/Non_TP"}
        """
        self.samples = []
        self.transform = transform
        
                               
        self._load_dir(root_dirs["Non_TP"], label=0)
                           
        self._load_dir(root_dirs["TP"], label=1)
        
                                                              
        if "Pseudo_Non_TP" in root_dirs:
            self._load_dir(root_dirs["Pseudo_Non_TP"], label=0, prefix="[Pseudo]")
        if "Pseudo_TP" in root_dirs:
            self._load_dir(root_dirs["Pseudo_TP"], label=1, prefix="[Pseudo]")
            
        print(f"Total samples: {len(self.samples)}")

    def _load_dir(self, dir_path, label, prefix=""):
        if not os.path.exists(dir_path):
            if not prefix:                                       
                print(f"Warning: {dir_path} does not exist")
            return
            
        files = glob.glob(os.path.join(dir_path, "*"))
        count = 0
        for f in files:
            if os.path.isdir(f): continue
            self.samples.append((f, label))
            count += 1
        print(f"{prefix} Loaded {count} images from {dir_path} (Label {label})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
                                            
        img = cv2.imread(img_path)
        if img is None:
                                                             
            img = np.zeros((224, 224, 3), dtype=np.uint8)
        
                                                         
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img)
        
        if self.transform:
            img_pil = self.transform(img_pil)
            
        return img_pil, label

                           
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

                                                                  
                                                  
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),                           
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.5),                    
        transforms.RandomRotation(15),                     
                                
        transforms.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.3, hue=0.1),                   
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 5))], p=0.7),                      
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

              
    root_dirs = {
        "TP": "TP", 
        "Non_TP": "Non_TP",
        "Pseudo_TP": "PseudoTrain/TP",
        "Pseudo_Non_TP": "PseudoTrain/Non_TP"
    }
    
    full_dataset = ElastoDataset(
        root_dirs=root_dirs,
        transform=train_transform 
    )
    
                                           
                                                      
                                               
    
    train_loader = DataLoader(full_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    
                 
    print("Initializing ResNet18...")
    model = models.resnet18(pretrained=True)
    
                                   
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2)
    
    model = model.to(device)
    
                                       
                                       
    count_tp = 113 + len(glob.glob("PseudoTrain/TP/*"))
    count_non_tp = 332 + len(glob.glob("PseudoTrain/Non_TP/*"))
    
    total_count = count_tp + count_non_tp
    weight_tp = total_count / (2 * count_tp)
    weight_non_tp = total_count / (2 * count_non_tp)
    
    class_weights = torch.tensor([weight_non_tp, weight_tp], dtype=torch.float32).to(device)
    print(f"Using Class Weights: Non_TP={weight_non_tp:.2f}, TP={weight_tp:.2f}")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
                             
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    print(f"Starting Training for {EPOCHS} epochs...")
    
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        scheduler.step()
        
        epoch_loss = running_loss / total
        epoch_acc = correct / total
        
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f}")
        sys.stdout.flush()

          
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train()
