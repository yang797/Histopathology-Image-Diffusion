"""Ignite metrics with explicit 2048-D pool features and 1000-class probabilities."""
import argparse
import json
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.models import inception_v3, Inception_V3_Weights
from tqdm.auto import tqdm
from common import Images, device_for


@torch.inference_mode()
def main():
    from ignite.metrics import FID, InceptionScore
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--real', required=True, help='Histopathology collection only')
    p.add_argument('--fake', required=True, help='Individual generated images; no grids')
    p.add_argument('--out', default='outputs/metrics.json')
    p.add_argument('--size', type=int, default=64, help='Training resolution, applied equally to real and fake images')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--n', type=int, default=5179)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--device', default='auto')
    args = p.parse_args()
    if args.n < 2 or args.batch_size < 1:
        p.error('n must be >=2 and batch-size positive')
    device = device_for(args.device)
    # Accumulate double-precision covariance on CPU; MPS lacks float64.
    fid = FID(num_features=2048, feature_extractor=nn.Identity(), device='cpu')
    score = InceptionScore(num_features=1000, feature_extractor=nn.Identity(), device='cpu')
    net = inception_v3(weights=Inception_V3_Weights.DEFAULT).to(device).eval()
    # Explicit ImageNet normalization below; disable torchvision's internal transform.
    net.transform_input = False
    feature = {}
    handle = net.avgpool.register_forward_hook(lambda module, inputs, output: feature.update(pool=output.flatten(1)))
    mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]
    real, fake = Images(args.real, args.size), Images(args.fake, args.size)
    n = min(args.n, len(real), len(fake))
    if n < 2:
        p.error('Need at least two real and fake images')
    if n < args.n:
        print(f'WARNING: only {n} matched images available (requested {args.n})')
    g = torch.Generator().manual_seed(args.seed)
    def loader(ds):
        indices = torch.randperm(len(ds), generator=g)[:n].tolist()
        return DataLoader(Images(paths=[ds.paths[i] for i in indices], size=args.size),
                          batch_size=args.batch_size, num_workers=args.workers)
    for rb, fb in tqdm(zip(loader(real), loader(fake)), total=(n+args.batch_size-1)//args.batch_size):
        extracted, probs = [], None
        for batch in (rb, fb):
            x = F.interpolate(batch.to(device), size=(299, 299), mode='bilinear', align_corners=False)
            logits = net((x-mean)/std)
            extracted.append(feature['pool'].cpu())
            probs = logits.softmax(dim=1).cpu()
        fid.update((extracted[1], extracted[0]))
        score.update(probs)
    handle.remove()
    result = {'fid': float(fid.compute()), 'inception_score': float(score.compute()), 'n_real': n, 'n_fake': n,
              'feature_extractor': 'torchvision Inception_V3_Weights.DEFAULT, pool3 2048-D',
              'preprocessing': f'Resize short side / center crop {args.size}; bilinear 299; ImageNet mean/std',
              'is_protocol': 'one global estimate, no splits',
              'reference': str(Path(args.real).resolve()), 'generated': str(Path(args.fake).resolve()),
              'seed': args.seed, 'torch_version': torch.__version__}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
