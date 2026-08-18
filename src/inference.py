from pathlib import Path
import numpy as np
import torch
from .model import ChipTruthNet
from .utils import load_npy, save_npy

MODEL_PATH = Path(__file__).resolve().parent.parent / 'models' / 'chiptruth_baseline.pth'

def load_model(device):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f'Trained checkpoint not found: {MODEL_PATH}')
    model = ChipTruthNet()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    return model.to(device).eval()

@torch.inference_mode()
def restore_array(model, arr, device):
    x = torch.from_numpy(arr).float().unsqueeze(0).unsqueeze(0).to(device)
    return np.clip(model(x).squeeze().cpu().numpy().astype(np.float32), 0, 1)

def restore_directory(input_dir, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(input_dir.glob('*.npy'))
    if not files:
        raise RuntimeError(f'No .npy files found in {input_dir}')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model(device)
    for src in files:
        save_npy(output_dir / src.name, restore_array(model, load_npy(src), device))
    print(f'Processed {len(files)} file(s) on {device}.')
