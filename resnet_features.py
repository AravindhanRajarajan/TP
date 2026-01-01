import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import numpy as np
import cv2
import os

class ResNetFeatureExtractor:
    def __init__(self):
                                   
                                                                      
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Check for fine-tuned weights
        self.model_path = "resnet_finetuned.pth"
        
        if os.path.exists(self.model_path):
            print(f"Loading Fine-Tuned Model from {self.model_path}...")
            # Load basic ResNet18
            self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            # Match the architecture used in training (2 classes)
            num_ftrs = self.model.fc.in_features
            self.model.fc = nn.Linear(num_ftrs, 2)
            # Load weights
            self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
            # Remove the FC layer to use as feature extractor
            self.model = nn.Sequential(*list(self.model.children())[:-1])
        else:
            print("Loading Standard ResNet18 (ImageNet)...")
            self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            self.model = nn.Sequential(*list(self.model.children())[:-1])
        
        self.model = self.model.to(self.device)
        self.model.eval()                         
        
        # Same preprocessing as training/testing
        self.preprocess = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                 std=[0.229, 0.224, 0.225]),
        ])
        
    def extract(self, img_bgr):
        """
        Extracts 512-dim feature vector from a BGR image (numpy array).
        """
                                     
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
                    
        input_tensor = self.preprocess(img_rgb)
        input_batch = input_tensor.unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            features = self.model(input_batch)
            
                                              
        return features.flatten().cpu().numpy()

            
if __name__ == "__main__":
    extractor = ResNetFeatureExtractor()
    dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
    feats = extractor.extract(dummy_img)
    print(f"Feature vector shape: {feats.shape}")
