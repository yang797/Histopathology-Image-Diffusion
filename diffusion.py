"""DDPM forward process and ancestral reverse sampling with fixed posterior variance."""
import torch
from torch import nn
from tqdm.auto import tqdm


class DDPM(nn.Module):
    def __init__(self, steps=1000):
        super().__init__()
        if steps < 2:
            raise ValueError('Diffusion steps must be >= 2')
        beta = torch.linspace(1e-4, 0.02, steps, dtype=torch.float64)
        alpha = 1 - beta
        abar = alpha.cumprod(0)
        prev = torch.cat([torch.ones(1, dtype=torch.float64), abar[:-1]])
        for name, value in {
            'beta': beta, 'abar': abar,
            'posterior_variance': beta * (1 - prev) / (1 - abar),
            'posterior_coef1': beta * prev.sqrt() / (1 - abar),
            'posterior_coef2': (1 - prev) * alpha.sqrt() / (1 - abar),
        }.items():
            self.register_buffer(name, value.float())
        self.steps = steps

    def q_sample(self, x0, t, noise):
        a = self.abar[t][:, None, None, None]
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    @torch.no_grad()
    def sample(self, model, n, size, generator=None, initial_noise=None, progress=True):
        device = self.beta.device
        shape = (n, 3, size, size)
        x = (torch.randn(shape, device=device, generator=generator) if initial_noise is None
             else initial_noise.clone().to(device))
        was_training = model.training
        model.eval()
        try:
            for i in tqdm(reversed(range(self.steps)), total=self.steps, desc='DDPM', leave=False, disable=not progress):
                t = torch.full((n,), i, device=device, dtype=torch.long)
                eps = model(x, t)
                # Clip predicted x_0 and recompute the posterior mean consistently.
                x0 = ((x - (1 - self.abar[i]).sqrt() * eps) / self.abar[i].sqrt()).clamp(-1, 1)
                x = self.posterior_coef1[i] * x0 + self.posterior_coef2[i] * x
                if i > 0:
                    x = x + self.posterior_variance[i].sqrt() * torch.randn(shape, device=device, generator=generator)
            return (x.clamp(-1, 1) + 1) / 2
        finally:
            model.train(was_training)
