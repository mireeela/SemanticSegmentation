import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from PIL import Image
import numpy as np
from matplotlib import pyplot as plt
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode
import os

DATA_PATH = "data/Freiburg_Forest_Dataset"
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 20

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

color_to_class = {
    (170, 170, 170): 1,     # class 1: Road
    (0, 255, 0): 2,         # class 2: Grass
    (102, 102, 51): 3,      # class 3: Vegetation
    (0, 60, 0): 4,          # class 4: Tree
    (0, 120, 255): 5,       # class 5: Sky
    (0, 0, 0): 6,           # class 6: Obstacle
}

class_colors = {v:k for k,v in color_to_class.items()}

NUM_CLASSES = 7

# mask
# transform the mask to tensor; custom transform
class MaskToTensor:
    def __init__(self, color_to_class: dict):
        self.color_to_class = color_to_class

    def __call__(self, mask):
        mask = np.array(mask.convert('RGB')) 
        h, w, _ = mask.shape
        output = torch.zeros((h, w), dtype=torch.long)

        for color, class_idx in self.color_to_class.items():
            color_mask = np.all(mask == color, axis=-1)
            output[color_mask] = class_idx

        return output

# dataset
class FreiburgForestDataset(Dataset):
    def __init__(self, path, image_transform=None, label_transform=None, train=True, limit=None):
        self.path = path
        self.limit = limit
        self.train = train
        self.image_transform = image_transform
        self.label_transform = label_transform
        
        self.files = self._get_files()
        self.data = []
        for image, mask in tqdm(self.files):
            self.data.append(self._process(image, mask))

    def _get_files(self):
        folder = 'train' if self.train else 'test'
        rgb_path = os.path.join(self.path, folder, "rgb")
        mask_path = os.path.join(self.path, folder, "GT_color")

        rgb_files = sorted(os.listdir(rgb_path))
        mask_files = sorted(os.listdir(mask_path))

        if self.limit:
            rgb_files = rgb_files[:self.limit]
            mask_files = mask_files[:self.limit]

        data_files = []
        for rgb_file, mask_file in zip(rgb_files, mask_files):
            rgb_image = os.path.join(rgb_path, rgb_file)
            segmentation_mask = os.path.join(mask_path, mask_file)
            data_files.append((rgb_image, segmentation_mask))

        return data_files

    
    def _process(self, image, mask):
        image = Image.open(image)
        mask = Image.open(mask)
        if self.image_transform:
            image = self.image_transform(image)
        if self.label_transform:
            mask = self.label_transform(mask)
        return image, mask

    def __len__(self):
       return len(self.files)
    
    def __getitem__(self, idx):
        return self.data[idx]

# transforms
# transform the image to tensor, resize, normalize
image_transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
# transform the label to tensor, resize
label_transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE, interpolation=InterpolationMode.NEAREST),
    MaskToTensor(color_to_class=color_to_class)
])

# model
class DownLayer(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DownLayer, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=2)

    def forward(self, x):
        x = self.conv(x)
        x = F.relu(x)

        return x
    
class UpLayerTranspose(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UpLayerTranspose, self).__init__()
        self.conv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=3, padding=1, output_padding=1, stride=2)

    def forward(self, x):
        x = self.conv(x)
        x = F.relu(x)

        return x
    
class UnetCNN(nn.Module):
    def __init__(self, input_dim=3, hidden_dims=[32, 64, 128], output_dim=7):
        super(UnetCNN, self).__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        
        # Encoder layers
        self.encoder_hidden_layers = nn.ModuleList()
        in_dim  = input_dim
        for i in range(0, len(hidden_dims)):
            self.encoder_hidden_layers.append(DownLayer(in_dim, hidden_dims[i]))
            in_dim = hidden_dims[i]
        
        # Decoder layers
        self.decoder_hidden_layers = nn.ModuleList()
        in_dim = hidden_dims[-1]
        for i in range(len(hidden_dims)-1, -1, -1):
            self.decoder_hidden_layers.append(UpLayerTranspose(in_dim * 2, hidden_dims[i - 1]))
            in_dim = hidden_dims[i - 1]
        self.output_layer = nn.Conv2d(in_dim, output_dim, kernel_size=3, padding=1)

    def forward(self, x):
        # list to store the output of the encoder layers
        output_encoder = []
        # forward pass trough the encoder
        for hidden_layer in self.encoder_hidden_layers:
            x = hidden_layer(x)
            x = F.relu(x)
            # store the output of the encoder layers
            output_encoder.append(x)
            
        # forward pass trough the decoder
        for i, hidden_layer in enumerate(self.decoder_hidden_layers):
            # concatenate the output of the encoder layers
            x = torch.cat([x, output_encoder[-i - 1]], dim=1)
            x = hidden_layer(x)
            x = F.relu(x)
        x = self.output_layer(x)

        return x

# training
def train_one_epoch(model, loader, optimizer, criterion):

    model.train()
    train_loss = 0

    for images, labels in loader:
        
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        output = model(images)
        
        loss = criterion(output, labels)
        
        loss.backward()
        
        optimizer.step()
        
        train_loss += loss.item()
    
    return train_loss / len(loader)

def evaluate_model(model, loader, criterion):
    model.eval()
    loss_total = 0

    with torch.no_grad():

        for imgs,masks in loader:

            imgs = imgs.to(device)
            masks = masks.to(device)

            outputs = model(imgs)

            loss = criterion(outputs,masks)

            loss_total += loss.item()

    return loss_total / len(loader)

# metrics
def compute_metrics(preds, labels, num_classes):
    preds = preds.cpu().numpy()
    labels = labels.cpu().numpy()

    pixel_acc = np.mean(preds == labels)

    ious = []
    for cls in range(num_classes):
        pred_inds = preds == cls
        label_inds = labels == cls

        intersection = np.logical_and(pred_inds, label_inds).sum()
        union = np.logical_or(pred_inds, label_inds).sum()

        if union == 0:
            ious.append(np.nan)
        else:
            ious.append(intersection / union)

    mean_iou = np.nanmean(ious)

    return pixel_acc, mean_iou

# visualization
def colorize_mask(mask):
    if isinstance(mask, torch.Tensor):
        mask = mask.numpy()

    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)

    for class_idx, color in class_colors.items():
        color_mask[mask == class_idx] = color

    return color_mask

def visualize_predictions(model, dataset, idx=0):
    model.eval()
    
    image, mask = dataset[idx]
    
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    
    image_vis = image * std + mean
    image_vis = image_vis.clamp(0, 1).permute(1, 2, 0).cpu().numpy()

    with torch.no_grad():
        pred = model(image.unsqueeze(0).to(device))
        pred = torch.argmax(pred.squeeze(), dim=0).cpu().numpy()

    

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.title("Image")
    plt.imshow(image_vis)
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.title("Ground Truth")
    plt.imshow(colorize_mask(mask))
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.title("Prediction")
    plt.imshow(colorize_mask(pred))
    plt.axis('off')

    plt.tight_layout()
    plt.show()

# main
def main():

    train_dataset = FreiburgForestDataset(
        DATA_PATH,
        image_transform,
        label_transform,
        train=True
    )

    test_dataset = FreiburgForestDataset(
        DATA_PATH,
        image_transform,
        label_transform,
        train=False
    )
    train_loader = DataLoader(train_dataset,batch_size=BATCH_SIZE,shuffle=True)
    test_loader = DataLoader(test_dataset,batch_size=BATCH_SIZE)

    model = UnetCNN().to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):

        train_loss = train_one_epoch(model,train_loader,optimizer,criterion)
        test_loss = evaluate_model(model,test_loader,criterion)

        print(f"Epoch {epoch+1}/{EPOCHS}  Train Loss:{train_loss:.4f}  Test Loss:{test_loss:.4f}")


    preds = []
    labels = []

    model.eval()
    with torch.no_grad():

        for imgs,masks in test_loader:

            imgs = imgs.to(device)

            out = model(imgs)

            preds.append(torch.argmax(out,1).cpu())
            labels.append(masks)

    preds = torch.cat(preds)
    labels = torch.cat(labels)

    acc,miou = compute_metrics(preds,labels,NUM_CLASSES)

    print(f"Pixel Accuracy: {acc:.4f}")
    print(f"Mean IoU: {miou:.4f}")

    visualize_predictions(model,test_dataset,idx=5)


if __name__ == "__main__":
    main()

