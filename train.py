"""Train: python train.py --data /path/to/Histopathology --out outputs/ddpm64"""
import argparse
import copy
import csv
import json
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm.auto import tqdm
from common import Images, device_for, seed_all
from model import UNet
from diffusion import DDPM


def plot_loss(history, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([r['epoch'] for r in history], [r['loss'] for r in history])
    ax.set(xlabel='Epoch', ylabel='Noise prediction MSE', title='DDPM training loss')
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True, help='ONLY the Histopathology collection, not the entire Kaggle archive')
    p.add_argument('--out', default='outputs/ddpm64')
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--size', type=int, default=64)
    p.add_argument('--base', type=int, default=64)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--dropout', type=float, default=.1)
    p.add_argument('--ema-decay', type=float, default=.999)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='auto')
    p.add_argument('--preview-every', type=int, default=20, help='0 disables previews')
    p.add_argument('--resume', help='Resume a trusted latest.pt checkpoint')
    p.add_argument('--overwrite', action='store_true', help='Allow a new run in an existing output directory')
    args = p.parse_args()
    if args.size < 8 or args.size % 8 or args.batch_size < 1 or args.epochs < 1:
        p.error('size must be a positive multiple of 8, epochs/batch-size must be positive')
    if not 0 <= args.ema_decay < 1 or args.preview_every < 0:
        p.error('Invalid EMA decay or preview frequency')
    seed_all(args.seed)
    device = device_for(args.device)
    out = Path(args.out)
    if (out / 'latest.pt').exists() and not args.resume and not args.overwrite:
        p.error('Output contains latest.pt; use --resume or choose another --out')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'samples').mkdir(exist_ok=True)
    dataset = Images(args.data, args.size, augment=True)
    print(f'Device: {device}; images: {len(dataset)}', flush=True)
    if len(dataset) != 5179:
        print('WARNING: homework specifies 5179 images. Verify that --data selects only Histopathology.', flush=True)
    loader_rng = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        pin_memory=device.type == 'cuda', generator=loader_rng)
    model = UNet(args.base, args.dropout).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    diffusion = DDPM(args.steps).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0)
    amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    start, updates, history = 1, 0, []
    fixed_noise = torch.randn((16, 3, args.size, args.size), generator=torch.Generator().manual_seed(123)).to(device)
    if args.resume:
        state = torch.load(args.resume, map_location='cpu', weights_only=False)
        for key in ['size', 'base', 'steps', 'dropout', 'batch_size', 'lr', 'ema_decay', 'seed', 'workers']:
            if state['config'][key] != vars(args)[key]:
                p.error(f'Resume requires the original --{key.replace("_", "-")}={state["config"][key]}')
        current_paths = [str(path.resolve()) for path in dataset.paths]
        if state['data_paths'] != current_paths:
            p.error('Resume dataset differs from the saved image manifest')
        model.load_state_dict(state['model'])
        ema.load_state_dict(state['ema'])
        opt.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        start, updates, history = state['epoch'] + 1, state['updates'], state['history']
        random.setstate(state['python_rng'])
        np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng'])
        loader_rng.set_state(state['loader_rng'])
        if device.type == 'cuda' and state['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
    config = vars(args).copy()
    config['n_images'] = len(dataset)
    config['parameters'] = sum(p.numel() for p in model.parameters())
    config['torch_version'] = torch.__version__
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    (out / 'image_manifest.txt').write_text('\n'.join(str(p.resolve()) for p in dataset.paths) + '\n')
    save_image(torch.stack([Images(paths=dataset.paths[:16], size=args.size)[i]
                            for i in range(min(16, len(dataset)))]), out / 'real_images.png', nrow=4)
    print(f'Parameters: {config["parameters"]:,}', flush=True)
    for epoch in range(start, args.epochs + 1):
        model.train()
        total, count = 0., 0
        started = time.time()
        bar = tqdm(loader, desc=f'Epoch {epoch}/{args.epochs}')
        for batch in bar:
            x0 = batch.to(device) * 2 - 1
            t = torch.randint(diffusion.steps, (x0.size(0),), device=device)
            noise = torch.randn_like(x0)
            xt = diffusion.q_sample(x0, t, noise)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                prediction = model(xt, t)
                loss = F.mse_loss(prediction.float(), noise.float())
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss at epoch {epoch}; latest.pt retains the last completed epoch')
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                updates += 1
                decay = min(args.ema_decay, (1 + updates) / (10 + updates))
                with torch.no_grad():
                    for target, source in zip(ema.parameters(), model.parameters()):
                        target.lerp_(source, 1 - decay)
            total += loss.item() * x0.size(0)
            count += x0.size(0)
            bar.set_postfix(mse=f'{total/count:.5f}')
        row = {'epoch': epoch, 'loss': total/count, 'seconds': time.time()-started, 'updates': updates}
        history.append(row)
        with (out / 'loss.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        plot_loss(history, out / 'loss_curve.png')
        if args.preview_every and (epoch % args.preview_every == 0 or epoch == args.epochs):
            g = torch.Generator(device=device).manual_seed(123) if device.type != 'mps' else None
            images = diffusion.sample(ema, 16, args.size, initial_noise=fixed_noise, generator=g)
            save_image(images, out / 'samples' / f'epoch_{epoch:04d}.png', nrow=4)
        state = {'config': config, 'epoch': epoch, 'updates': updates, 'history': history,
                 'model': model.state_dict(), 'ema': ema.state_dict(), 'optimizer': opt.state_dict(),
                 'scaler': scaler.state_dict(), 'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
                 'torch_rng': torch.get_rng_state(), 'loader_rng': loader_rng.get_state(),
                 'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None,
                 'data_paths': [str(path.resolve()) for path in dataset.paths]}
        tmp = out / 'latest.tmp'
        torch.save(state, tmp)
        os.replace(tmp, out / 'latest.pt')
        print(f'Epoch {epoch}: MSE={row["loss"]:.6f}; {row["seconds"]:.1f}s (training)', flush=True)


if __name__ == '__main__':
    main()
