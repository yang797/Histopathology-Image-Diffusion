import argparse
import json
from pathlib import Path
import torch
from torchvision.utils import save_image
from common import device_for, load_model, seed_all


def main():
    p = argparse.ArgumentParser(description='Generate individual PNG files with ancestral DDPM sampling')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out', default='outputs/generated')
    p.add_argument('--n', type=int, default=5179)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--device', default='auto')
    args = p.parse_args()
    if args.n < 1 or args.batch_size < 1:
        p.error('n and batch-size must be positive')
    seed_all(args.seed)
    device = device_for(args.device)
    model, diffusion, cfg, state = load_model(args.checkpoint, device)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        p.error('Choose an empty --out directory to avoid mixing samples from different runs')
    out.mkdir(parents=True, exist_ok=True)
    g = torch.Generator(device=device).manual_seed(args.seed) if device.type != 'mps' else None
    grid = []
    for start in range(0, args.n, args.batch_size):
        images = diffusion.sample(model, min(args.batch_size, args.n-start), cfg['size'], generator=g).cpu()
        for offset, image in enumerate(images):
            save_image(image, out / f'{start+offset:06d}.png')
            if len(grid) < 64:
                grid.append(image)
        print(f'Generated {start+len(images)}/{args.n}', flush=True)
    # Grid is outside the directory evaluated by evaluate.py.
    save_image(torch.stack(grid), out.parent / f'{out.name}_grid.png', nrow=8)
    (out / 'sampling.json').write_text(json.dumps({**vars(args), 'epoch': state['epoch'],
                                                 'sampler': 'ancestral DDPM', 'steps': cfg['steps']}, indent=2))


if __name__ == '__main__':
    main()
