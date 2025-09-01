import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# Acá está eñ Dataset
train_data = datasets.ImageFolder(root="data/train", transform=transform)
test_data = datasets.ImageFolder(root="data/test", transform=transform)

# DataLoader 
train_loader = DataLoader(train_data, batch_size=4, shuffle=True)
test_loader = DataLoader(test_data, batch_size=4, shuffle=False)

# Se verifican las clases y ka cantidad de imágenes
print("Clases:", train_data.classes)
print("Cantidad de imágenes en train:", len(train_data))
print("Cantidad de imágenes en test:", len(test_data))
