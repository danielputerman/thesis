'''
Residual codes: a second, small autoencoder trained on what the ConvAE fails to reconstruct (x - x_hat), so details the 32-number
code drops (collars, buttons, pockets) get a code of their own. Combined with the ConvAE code, (z, z_res) can separate samples
whose z alone overlaps the nulls'.

Everything here is unsupervised and treats all H1 samples the same, so scores over these codes keep calibration and test exchangeable.
'''
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from . import common


class ResidualAE(nn.Module):
    '''
    A small convolutional autoencoder for residual images (values in [-1, 1]). Same layout as ConvAE with half the channels, and a
    linear (not sigmoid) output, since residuals are signed. forward() returns (x_hat, code, logvar=0), like ConvAE.
    '''
    def __init__(self, latent_dim: int, image_size: int = 28) -> None:
        super().__init__()
        self.image_size = image_size
        side = image_size // 4
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * side * side, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32 * side * side),
            nn.ReLU(),
            nn.Unflatten(1, (32, side, side)),
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encoder(x.view(-1, 1, self.image_size, self.image_size))
        x_hat = self.decoder(z).view(-1, self.image_size * self.image_size)
        return x_hat, z, torch.zeros_like(z)


def get_reconstructions(model: nn.Module, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    '''(codes, flattened reconstructions) of images, in eval mode, in batches. Both come back on the CPU.'''
    codes, reconstructions = [], []
    with torch.no_grad():
        model.eval()
        for batch in images.split(common.get_scoring_batch_size()):
            x_hat, code, _ = model(batch.to(common.DEVICE))
            codes.append(code.cpu())
            reconstructions.append(x_hat.cpu())
    return torch.cat(codes), torch.cat(reconstructions)


def get_residuals(convae: nn.Module, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    '''(ConvAE codes, residuals x - x_hat flattened) of images.'''
    codes, reconstructions = get_reconstructions(convae, images)
    return codes, images.detach().cpu().reshape(len(images), -1).float() - reconstructions


def train_residual_ae(residuals: torch.Tensor, latent_dim: int, seed: int, epochs: int = 10, batch_size: int = 32,
                      learning_rate: float = 1e-3) -> ResidualAE:
    '''Trains a ResidualAE on residual images with a summed MSE loss (Adam, as the ConvAE). Seeded, so runs are repeatable.'''
    generator = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    model = ResidualAE(latent_dim).to(common.DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loader = DataLoader(TensorDataset(residuals), batch_size=batch_size, shuffle=True, generator=generator)
    for _ in range(epochs):
        model.train()
        for (x,) in loader:
            x = x.to(common.DEVICE)
            x_hat, _, _ = model(x)
            loss = nn.functional.mse_loss(x_hat, x, reduction='sum')
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model


def block_scale(h0_block: np.ndarray) -> tuple[np.ndarray, float]:
    '''(H0 mean, H0 total standard deviation) of a code block: sqrt of the trace of its H0 covariance.'''
    return h0_block.mean(axis=0), float(np.sqrt(h0_block.var(axis=0).sum()))


def combine_codes(h0_z: np.ndarray, h1_z: np.ndarray, h0_extra: np.ndarray, h1_extra: np.ndarray,
                  weight: float) -> tuple[np.ndarray, np.ndarray]:
    '''
    (H0, H1) codes (z, extra). z is kept as it is; the extra block is centred on its H0 mean and rescaled so its H0 total standard
    deviation is weight x z's. Scaling the block as a whole keeps its own geometry (no per-dimension whitening, which hurt kNN).
    Only H0 statistics are used, so H1 samples are all treated the same.
    '''
    _, z_scale = block_scale(h0_z)
    extra_mean, extra_scale = block_scale(h0_extra)
    factor = weight * z_scale / extra_scale
    return (np.hstack((h0_z, (h0_extra - extra_mean) * factor)), np.hstack((h1_z, (h1_extra - extra_mean) * factor)))
