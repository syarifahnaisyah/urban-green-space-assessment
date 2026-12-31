"""
Group 7 - U-Net land-cover model (Part 3, Syer)
Use this file together with best_model.pth.

Classes (Kimi's mask numbering):
    0 building (impervious) | 1 road (impervious) | 2 water | 3 bare soil | 4 vegetation (green space)
    255 in masks = ignored (LoveDA background + no-data); the model never predicts it.

Example:
    from unet_model import load_model, predict, coverage, colorize
    model = load_model('best_model.pth')
    mask = predict(model, 'some_tile.png')     # H x W array of class numbers 0-4
    print(coverage(mask))                      # % per class, green space, impervious
    colour_map = colorize(mask)                # H x W x 3 colour image for the dashboard
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

CLASS_NAMES = ['building', 'road', 'water', 'bare_soil', 'vegetation']   # index = class number
NUM_CLASSES = len(CLASS_NAMES)
IGNORE = 255
VEG = CLASS_NAMES.index('vegetation')                                    # 4
IMPERVIOUS = [CLASS_NAMES.index('building'), CLASS_NAMES.index('road')]  # [0, 1]

# Colour for each class in the segmentation map (RGB)
PALETTE = np.array([
    [220, 20, 60],    # building   - red
    [90, 90, 90],     # road       - dark grey
    [30, 144, 255],   # water      - blue
    [210, 180, 140],  # bare soil  - tan
    [34, 139, 34],    # vegetation - green
], dtype=np.uint8)

# Same preprocessing as in training
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def prep_image(img):
    """H x W x 3 image (0-255) -> normalised tensor [3, H, W]."""
    img = np.asarray(img).astype(np.float32)
    if img.ndim == 3 and img.shape[0] == 3 and img.shape[-1] != 3:
        img = img.transpose(1, 2, 0)
    if img.max() > 1.5:
        img = (img / 255.0 - MEAN) / STD
    elif img.min() >= 0:
        img = (img - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)


# ---------------- U-Net ----------------
class DoubleConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.block(x)


class Up(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cin // 2, 2, stride=2)
        self.conv = DoubleConv(cin, cout)

    def forward(self, x, skip):
        x = self.up(x)
        return self.conv(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, b=32):
        super().__init__()
        self.enc1 = DoubleConv(3, b)
        self.enc2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(b, 2 * b))
        self.enc3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(2 * b, 4 * b))
        self.enc4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(4 * b, 8 * b))
        self.bottleneck = nn.Sequential(nn.MaxPool2d(2), DoubleConv(8 * b, 16 * b))
        self.up1, self.up2 = Up(16 * b, 8 * b), Up(8 * b, 4 * b)
        self.up3, self.up4 = Up(4 * b, 2 * b), Up(2 * b, b)
        self.out = nn.Conv2d(b, num_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x); e2 = self.enc2(e1); e3 = self.enc3(e2); e4 = self.enc4(e3)
        x = self.bottleneck(e4)
        x = self.up1(x, e4); x = self.up2(x, e3); x = self.up3(x, e2); x = self.up4(x, e1)
        return self.out(x)


# ---------------- Use the model ----------------
def load_model(path='best_model.pth', device=None):
    """Load the trained model. Works with or without a GPU."""
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = UNet().to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    print(f"Loaded U-Net from epoch {ckpt.get('epoch')} (val mIoU {ckpt.get('miou', float('nan')):.3f}) on {device}")
    return model


@torch.no_grad()
def predict(model, image):
    """image: file path or H x W x 3 array (any size). Returns H x W array of class numbers 0-4."""
    if isinstance(image, str):
        image = np.load(image) if image.endswith('.npy') else np.array(Image.open(image).convert('RGB'))
    device = next(model.parameters()).device
    x = prep_image(image).unsqueeze(0).to(device)
    h, w = x.shape[-2:]
    ph, pw = (16 - h % 16) % 16, (16 - w % 16) % 16          # U-Net needs size divisible by 16
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode='reflect')
    model.eval()
    return model(x)[..., :h, :w].argmax(1)[0].cpu().numpy().astype(np.uint8)


def coverage(mask):
    """Coverage (%) = class pixels / total pixels x 100, plus green space and impervious totals."""
    valid = mask[mask != IGNORE]
    counts = np.bincount(valid.ravel(), minlength=NUM_CLASSES)
    pct = 100.0 * counts / max(counts.sum(), 1)
    out = {name: round(float(p), 2) for name, p in zip(CLASS_NAMES, pct)}
    out['green_space'] = out['vegetation']
    out['impervious'] = round(out['building'] + out['road'], 2)
    return out


def colorize(mask):
    """Class mask -> colour image (H x W x 3). Ignored pixels (255) are black."""
    out = np.zeros((*mask.shape, 3), dtype=np.uint8)
    ok = mask != IGNORE
    out[ok] = PALETTE[mask[ok]]
    return out
