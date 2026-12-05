import random
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset
from torchvision import transforms

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_for(name='auto'):
    if name != 'auto':
        return torch.device(name)
    return torch.device('cuda' if torch.cuda.is_available() else
                        'mps' if torch.backends.mps.is_available() else 'cpu')


class Images(Dataset):
    def __init__(self, root=None, size=64, augment=False, paths=None):
        self.paths = ([Path(p) for p in paths] if paths is not None else
                      sorted(p for p in Path(root).rglob('*')
                             if p.is_file() and p.suffix.lower() in EXTENSIONS
                             and not any(s.startswith('.') for s in p.parts)))
        if not self.paths:
            raise ValueError(f'No images found under {root}')
        ops = [transforms.Resize(size), transforms.CenterCrop(size)]
        if augment:
            ops += [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()]
        self.transform = transforms.Compose(ops + [transforms.ToTensor()])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(ImageOps.exif_transpose(image).convert('RGB'))


def load_model(checkpoint, device):
    from model import UNet
    from diffusion import DDPM
    # Only load checkpoints produced by this project (optimizer/RNG state included).
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    cfg = state['config']
    model = UNet(cfg['base'], cfg['dropout']).to(device)
    model.load_state_dict(state['ema'])
    model.eval()
    return model, DDPM(cfg['steps']).to(device), cfg, state
