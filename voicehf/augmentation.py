"""Feature-level augmentation, applied inside the training fold.

Eight settings are compared: no augmentation, SMOTE, a class-conditional DDPM,
and five perturbation methods that resample real rows and distort them
(jitter, scaling, masking, mixup, swap noise).

Every augmenter shares one contract::

    augment(Z, y, seed, expand_factor=1.0) -> (Z_aug, y_aug)

``Z`` is the preprocessed training split of a single fold, after that fold's
scaler and PCA. Nothing here ever sees the held-out rows. This matters: fitting
a generator on the full dataset before splitting lets information from the test
fold reach the training set through the synthetic samples, which inflates the
result.

The Voice_HF design is balanced by construction, since every patient
contributes one admission and one discharge row. Balancing alone is therefore a
no-op, and ``expand_factor`` above 1.0 is what actually grows the training
split.
"""

import hashlib
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

T_STEPS = 200
BETA_START, BETA_END = 1e-4, 0.02
DDPM_HIDDEN = 256
TIME_EMBED_DIM = 128
DDPM_EPOCHS = 800

# The diffusion models here are small enough that the CPU is not the
# bottleneck, and it keeps sampling reproducible across machines.
DEVICE = torch.device("cpu")


def _timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device) / max(half, 1)
    )
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class _Denoiser(nn.Module):
    """Noise-predicting MLP with a sinusoidal timestep embedding."""

    def __init__(self, dim, hidden=DDPM_HIDDEN, time_embed=TIME_EMBED_DIM):
        super().__init__()
        self.time_embed = time_embed
        self.in_proj = nn.Linear(dim, hidden)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )
        self.block1 = nn.Sequential(
            nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.SiLU()
        )
        self.block2 = nn.Sequential(
            nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.SiLU()
        )
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, dim))

    def forward(self, x, t):
        h = self.in_proj(x) + self.time_mlp(_timestep_embedding(t, self.time_embed))
        h = h + self.block1(h)
        h = h + self.block2(h)
        return self.out(h)


class _DDPM:
    """Denoising diffusion model over a single class's feature rows."""

    def __init__(self, dim, seed):
        self.dim = dim
        self.seed = seed
        self.betas = torch.linspace(BETA_START, BETA_END, T_STEPS)
        self.alphas = 1.0 - self.betas
        self.alpha_bar = torch.cumprod(self.alphas, dim=0)
        self.model = None

    def fit(self, X, epochs):
        torch.manual_seed(self.seed)
        model = _Denoiser(self.dim).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        X_t = torch.tensor(X, dtype=torch.float32, device=DEVICE)
        alpha_bar = self.alpha_bar.to(DEVICE)
        n_rows = len(X_t)
        generator = torch.Generator(device=DEVICE).manual_seed(self.seed)

        model.train()
        for _ in range(epochs):
            t = torch.randint(0, T_STEPS, (n_rows,), generator=generator, device=DEVICE)
            noise = torch.randn(X_t.shape, generator=generator, device=DEVICE)
            a = alpha_bar[t][:, None]
            x_noisy = torch.sqrt(a) * X_t + torch.sqrt(1 - a) * noise
            loss = F.mse_loss(model(x_noisy, t), noise)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

        self.model = model.eval()
        return self

    @torch.no_grad()
    def sample(self, n_samples, seed):
        if n_samples <= 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        generator = torch.Generator(device=DEVICE).manual_seed(seed)
        betas = self.betas.to(DEVICE)
        alphas = self.alphas.to(DEVICE)
        alpha_bar = self.alpha_bar.to(DEVICE)

        x = torch.randn(n_samples, self.dim, generator=generator, device=DEVICE)
        for step in reversed(range(T_STEPS)):
            t = torch.full((n_samples,), step, dtype=torch.long, device=DEVICE)
            eps = self.model(x, t)
            coef = betas[step] / torch.sqrt(1 - alpha_bar[step])
            mean = (x - coef * eps) / torch.sqrt(alphas[step])
            if step > 0:
                noise = torch.randn(n_samples, self.dim, generator=generator,
                                    device=DEVICE)
                x = mean + torch.sqrt(betas[step]) * noise
            else:
                x = mean
        return x.cpu().numpy()


# A fold's preprocessed training features are the same for every architecture
# scored on that fold, so the per-class diffusion model is fit once per fold and
# reused rather than refit for each architecture. The key covers everything that
# would change the samples.
_SAMPLE_CACHE = {}


def _target_count(counts, expand_factor):
    """Rows per class after augmentation."""
    return int(round(counts.max() * max(expand_factor, 1.0)))


def ddpm_oversample(Z, y, seed, expand_factor=1.0, epochs=DDPM_EPOCHS,
                    min_per_class=6):
    """Fit one diffusion model per class and append samples from it."""
    Z = np.asarray(Z, dtype=np.float32)
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        return Z, y

    target = _target_count(counts, expand_factor)
    key = (hashlib.md5(Z.tobytes()).hexdigest(), len(y), int(np.sum(y)),
           seed, target, epochs)

    if key in _SAMPLE_CACHE:
        extra_Z, extra_y = _SAMPLE_CACHE[key]
    else:
        extra_Z, extra_y = [], []
        for offset, label in enumerate(classes):
            rows = Z[y == label]
            needed = target - len(rows)
            if needed <= 0 or len(rows) < min_per_class:
                continue
            ddpm = _DDPM(Z.shape[1], seed=seed + offset).fit(rows, epochs=epochs)
            samples = ddpm.sample(needed, seed=seed + 100 + offset)
            extra_Z.append(samples.astype(np.float32))
            extra_y.append(np.full(needed, label, dtype=y.dtype))
        _SAMPLE_CACHE[key] = (extra_Z, extra_y)

    if not extra_Z:
        return Z, y
    return (np.vstack([Z] + extra_Z).astype(np.float32),
            np.concatenate([y] + extra_y))


def _oversample_by_transform(Z, y, seed, expand_factor, transform, min_per_class=4):
    """Draw real same-class rows with replacement and perturb them.

    ``transform(drawn, class_rows, rng)`` returns the synthetic rows.
    """
    Z = np.asarray(Z, dtype=np.float32)
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        return Z, y

    target = _target_count(counts, expand_factor)
    rng = np.random.RandomState(seed)
    extra_Z, extra_y = [], []

    for label in classes:
        rows = Z[y == label]
        needed = target - len(rows)
        if needed <= 0 or len(rows) < min_per_class:
            continue
        drawn = rows[rng.randint(0, len(rows), size=needed)]
        extra_Z.append(transform(drawn, rows, rng).astype(np.float32))
        extra_y.append(np.full(needed, label, dtype=y.dtype))

    if not extra_Z:
        return Z, y
    return (np.vstack([Z] + extra_Z).astype(np.float32),
            np.concatenate([y] + extra_y))


def jitter_oversample(Z, y, seed, expand_factor=1.0, sigma=0.1):
    """Additive Gaussian noise, in standardized feature units."""
    def transform(drawn, rows, rng):
        return drawn + rng.normal(0.0, sigma, size=drawn.shape)
    return _oversample_by_transform(Z, y, seed, expand_factor, transform)


def scaling_oversample(Z, y, seed, expand_factor=1.0, sigma=0.1):
    """Per-row magnitude warp by a factor drawn from N(1, sigma)."""
    def transform(drawn, rows, rng):
        return drawn * rng.normal(1.0, sigma, size=(drawn.shape[0], 1))
    return _oversample_by_transform(Z, y, seed, expand_factor, transform)


def mask_oversample(Z, y, seed, expand_factor=1.0, frac=0.15):
    """Feature cutout: zero a random fraction of features per row."""
    def transform(drawn, rows, rng):
        keep = (rng.rand(*drawn.shape) >= frac).astype(np.float32)
        return drawn * keep
    return _oversample_by_transform(Z, y, seed, expand_factor, transform)


def mixup_oversample(Z, y, seed, expand_factor=1.0, alpha=0.4):
    """Convex blend of two rows of the same class, so the label is preserved."""
    def transform(drawn, rows, rng):
        partner = rows[rng.randint(0, len(rows), size=drawn.shape[0])]
        lam = rng.beta(alpha, alpha, size=(drawn.shape[0], 1)).astype(np.float32)
        return lam * drawn + (1 - lam) * partner
    return _oversample_by_transform(Z, y, seed, expand_factor, transform)


def swap_oversample(Z, y, seed, expand_factor=1.0, frac=0.15):
    """Swap noise: take a random fraction of features from another same-class row."""
    def transform(drawn, rows, rng):
        donor = rows[rng.randint(0, len(rows), size=drawn.shape[0])]
        swap = rng.rand(*drawn.shape) < frac
        out = drawn.copy()
        out[swap] = donor[swap]
        return out
    return _oversample_by_transform(Z, y, seed, expand_factor, transform)


def smote_oversample(Z, y, seed, expand_factor=1.0, min_per_class=6):
    """SMOTE under the same target policy as the other methods."""
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError:
        return Z, y

    Z = np.asarray(Z, dtype=np.float32)
    y = np.asarray(y).astype(int)
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2 or counts.min() < min_per_class:
        return Z, y

    target = _target_count(counts, expand_factor)
    strategy = {int(c): max(target, int(n)) for c, n in zip(classes, counts)}
    k = int(min(5, counts.min() - 1))
    if k < 1:
        return Z, y

    Z_res, y_res = SMOTE(random_state=seed, k_neighbors=k,
                         sampling_strategy=strategy).fit_resample(Z, y)
    return Z_res.astype(np.float32), y_res.astype(np.float32)


AUGMENTERS = {
    "none": lambda Z, y, seed, expand_factor=1.0: (Z, y),
    "smote": smote_oversample,
    "ddpm": ddpm_oversample,
    "scaling": scaling_oversample,
    "mask": mask_oversample,
    "swap": swap_oversample,
    "jitter": jitter_oversample,
    "mixup": mixup_oversample,
}

# Column order used in the paper's augmentation table.
ALL_AUGS = ["none", "smote", "ddpm", "scaling", "mask", "swap", "jitter", "mixup"]


def apply_augmentation(Z, y, seed, aug, expand_factor=1.0):
    """Dispatch to a named augmenter. 'none' and unknown names are the identity."""
    fn = AUGMENTERS.get(aug)
    if fn is None or aug == "none":
        return Z, y
    return fn(Z, y, seed, expand_factor=expand_factor)
