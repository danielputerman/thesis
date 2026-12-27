'''
Mixture-prior VAE: a convolutional VAE whose latent prior is the mixture (1 - pi) p0 + pi p1, for novelty detection.

H0 samples (known nulls) are tied to the null component p0. H1 samples (calibration nulls + test samples, all labelled 1) are free
to use either component, so the model can only tell H1 nulls from positives by their images, never by their labels. Each H1 sample
is scored by its posterior log-odds of belonging to p1. Only the H0 vs H1 labels are used, and all H1 samples are treated the same,
so the calibration and test scores stay exchangeable, as knockoff counting needs.

Training alternates an epoch of gradient steps on the encoder and decoder (with the prior fixed) with an EM fit of the prior:
- p0, a mixture of diagonal normals, is fitted to the H0 codes only. It must match the actual density of the null codes: with a
  fixed p0 = N(0, I), p1 settles where the null codes are denser than N(0, I), and scores the nulls as positives.
- p1, a mixture of positive_components diagonal normals, and pi are then fitted to the H1 codes, with p0 fixed, so p1 can only
  explain what p0 can't.
Both fits use each sample's whole q(z|x) (its mean and variance), as the ELBO does. Fitting by gradient descent instead fails:
while p1 sits away from the codes it gets almost no gradient, and dies.
'''
import math
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from . import common
from .data import Sample
from .models import ScoreOutput


LOG_2PI = math.log(2 * math.pi)
MIN_VAR = 1e-3 # Floor of the prior normals' variances
MIN_POSITIVE_SHARE = 1e-6 # Floor of pi: p1 has emptied


def log_normal(z: torch.Tensor, mean: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
    '''Log density of the diagonal normal N(mean, var) at z, summed over the last (latent) dimension.'''
    return -0.5 * (LOG_2PI + var.log() + (z - mean) ** 2 / var).sum(-1)


def log_student_t(z: torch.Tensor, mean: torch.Tensor, scale_var: torch.Tensor, dof: float) -> torch.Tensor:
    '''
    Log density at z of the multivariate Student-t with dof degrees of freedom, location mean and diagonal scale matrix scale_var
    (the last dimension is the latent one). Heavier tailed than a normal; it tends to the normal N(mean, scale_var) as dof grows.
    '''
    dim = z.shape[-1]
    mahalanobis = ((z - mean) ** 2 / scale_var).sum(-1)
    return (math.lgamma((dof + dim) / 2) - math.lgamma(dof / 2) - dim / 2 * math.log(dof * math.pi)
            - 0.5 * scale_var.log().sum(-1) - (dof + dim) / 2 * torch.log1p(mahalanobis / dof))


class MixturePriorVAE(nn.Module):
    '''
    The ConvAE architecture, made variational (the encoder outputs a mean and a log-variance), with a two-component mixture prior:
    p0 (nulls) is a mixture of null_components diagonal normals, and p1 (positives) of positive_components diagonal normals.
    forward() has the same outputs as ConvAE / VAEFC (x_hat, mean, logvar); in eval mode the decoder gets the mean, so the codes
    are deterministic. Train with train_mixture_vae.

    Parameters:
        positive_share_prior: (a, b) of the Beta prior on the positive share pi. The default Beta(1, 10) has mean 0.09 and puts
                              most of its mass below 0.25, building in "few, possibly no, positives", but lets the data move pi.
        kl_samples: Monte Carlo samples of z for the KL terms (they have no closed form under mixture priors).
        kl_weight: The weight of the KL terms (beta, as in a beta-VAE). Above 1, the prior pulls the codes harder into its
                   components, at some cost to the reconstructions.
        positive_components: The number of normals in p1. With one, p1 may be too narrow for the positives, and lose them to p0.
        initial_positive_share: Where pi starts in each fresh start of p1 (and the share of the worst explained H1 codes p1
                                starts from). By default the prior's mean, a / (a + b); set it to change the prior alone.
        positive_distribution: 'normal' (the default) or 'student_t': p1 as one multivariate Student-t with diagonal scale and
                               positive_dof degrees of freedom (fixed), whose heavier tails may claim positives a normal misses.
                               For the t, the densities averaged over q(z|x) (E steps and scores) are approximated by a t whose
                               scale is the t's plus the encoder's variance, as is exact for a normal; the ELBO and the gain use the
                               exact t density at sampled codes.
    '''

    def __init__(self, latent_dim: int = 32, image_size: int | None = None, null_components: int = 10,
                 positive_share_prior: tuple[float, float] = (1, 10), kl_samples: int = 4, kl_weight: float = 1,
                 positive_components: int = 1, initial_positive_share: float | None = None,
                 positive_distribution: str = 'normal', positive_dof: float = 10) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.image_size = image_size or common.IMAGE_SIZE
        assert self.image_size % 4 == 0, F"MixturePriorVAE needs an image size divisible by 4 (got {self.image_size})"
        side = self.image_size // 4
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * side * side, 2 * latent_dim), # Mean and log-variance
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64 * side * side),
            nn.ReLU(),
            nn.Unflatten(1, (64, side, side)),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )
        # The prior (fitted by fit_prior, not by gradient descent). Until the first fit, p0 is N(0, I) and p1 is unused (pi = 0).
        self.register_buffer('null_means', torch.zeros(null_components, latent_dim))
        self.register_buffer('null_vars', torch.ones(null_components, latent_dim))
        self.register_buffer('null_weights', torch.full((null_components,), 1 / null_components))
        self.register_buffer('positive_means', torch.zeros(positive_components, latent_dim))
        self.register_buffer('positive_vars', torch.ones(positive_components, latent_dim))
        self.register_buffer('positive_weights', torch.full((positive_components,), 1 / positive_components))
        self.register_buffer('positive_share', torch.tensor(0.0))
        self.register_buffer('prior_fitted', torch.tensor(False)) # p0 was fitted
        self.positive_share_history: list[float] = [] # pi after each fit_prior
        self.positive_share_prior = positive_share_prior
        a, b = positive_share_prior
        self.initial_positive_share = initial_positive_share if initial_positive_share is not None else a / (a + b)
        assert positive_distribution in ('normal', 'student_t'), F"Unknown positive distribution: {positive_distribution}"
        assert positive_distribution == 'normal' or positive_components == 1, 'A Student-t p1 has one component'
        self.positive_distribution = positive_distribution
        self.positive_dof = positive_dof
        self.kl_samples = kl_samples
        self.kl_weight = kl_weight

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, logvar = self.encoder(x.view(-1, 1, self.image_size, self.image_size)).chunk(2, dim=1)
        return mean, logvar.clamp(-10, 10)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, logvar = self.encode(x)
        z = mean + torch.randn_like(mean) * (0.5 * logvar).exp() if self.training else mean
        x_hat = self.decoder(z).view(-1, self.image_size * self.image_size) # Flattened, same as ConvAE / VAEFC
        return x_hat, mean, logvar

    def null_component_log_densities(self, z: torch.Tensor, extra_var: torch.Tensor | None = None) -> torch.Tensor:
        '''
        log(w_k N(z; m_k, v_k)) for each of p0's normals k, shape (..., components). With extra_var (the encoder's variance), the
        density is of z ~ q(z|x) averaged over q, which has a closed form for normals: the normal's variance plus the encoder's.
        '''
        extra = (extra_var if extra_var is not None else torch.zeros_like(z)).unsqueeze(-2)
        return log_normal(z.unsqueeze(-2), self.null_means, self.null_vars + extra) + self.null_weights.log()

    def null_log_density(self, z: torch.Tensor, extra_var: torch.Tensor | None = None) -> torch.Tensor:
        '''log p0(z), with extra_var as in null_component_log_densities.'''
        return torch.logsumexp(self.null_component_log_densities(z, extra_var), dim=-1)

    def positive_component_log_densities(self, z: torch.Tensor, extra_var: torch.Tensor | None = None) -> torch.Tensor:
        '''log(w_j N(z; m_j, v_j)) for each of p1's normals j, as null_component_log_densities.'''
        extra = (extra_var if extra_var is not None else torch.zeros_like(z)).unsqueeze(-2)
        if self.positive_distribution == 'student_t':
            return log_student_t(z.unsqueeze(-2), self.positive_means, self.positive_vars + extra, self.positive_dof) + self.positive_weights.log()
        return log_normal(z.unsqueeze(-2), self.positive_means, self.positive_vars + extra) + self.positive_weights.log()

    def positive_log_density(self, z: torch.Tensor, extra_var: torch.Tensor | None = None) -> torch.Tensor:
        '''log p1(z), with extra_var as in null_component_log_densities.'''
        return torch.logsumexp(self.positive_component_log_densities(z, extra_var), dim=-1)

    def loss(self, x_hat: torch.Tensor, x: torch.Tensor, mean: torch.Tensor, logvar: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        '''
        Negative ELBO, summed over the mini-batch (same signature as the losses in training.py), with the prior fixed:
        H0 (y = 0): reconstruction + KL(q(z|x) || p0).
        H1 (y = 1): reconstruction + KL(q(z|x) || (1 - pi) p0 + pi p1).
        Both KL terms are estimated from kl_samples samples of z, and weighted by kl_weight.
        '''
        reconstruction = nn.functional.binary_cross_entropy(x_hat, x.view(x_hat.shape), reduction='sum')
        is_null = (y == 0).to(mean.device)
        std = (0.5 * logvar).exp()
        z = mean.unsqueeze(0) + torch.randn((self.kl_samples, *mean.shape), device=mean.device) * std.unsqueeze(0)
        neg_entropy = -0.5 * (LOG_2PI + 1 + logvar).sum(-1) # E_q[log q(z|x)], in closed form
        log_null = self.null_log_density(z)
        kl_h0 = neg_entropy - log_null.mean(0)
        if self.positive_share > 0:
            log_mixture = torch.logsumexp(torch.stack((log_null + torch.log1p(-self.positive_share),
                                                       self.positive_log_density(z) + self.positive_share.log())), dim=0)
        else:
            log_mixture = log_null
        kl_h1 = neg_entropy - log_mixture.mean(0)
        return reconstruction + self.kl_weight * torch.where(is_null, kl_h0, kl_h1).sum()

    def positive_log_odds(self, mean: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
        '''log P(p1 | x) - log P(p0 | x), for samples with q(z|x) = N(mean, var) (higher = more likely positive).'''
        return (self.positive_log_density(mean, var) + self.positive_share.log()
                - self.null_log_density(mean, var) - torch.log1p(-self.positive_share))

    @torch.no_grad()
    def fit_prior(self, h0_mean: torch.Tensor, h0_var: torch.Tensor, h1_mean: torch.Tensor, h1_var: torch.Tensor,
                  iterations: int = 50, fit_positive: bool = True, positive_starts: int = 0) -> None:
        '''
        EM fits of the prior, warm-started from the last fit:
        1. p0 to the H0 codes.
        2. Unless fit_positive is False (a warm-up: p1 stays unused), p1 and pi to the H1 codes, with p0 fixed: maximizes
           sum_i log((1 - pi) p0_i + pi p1_i) + log Beta(pi; a, b), where p_i is the density averaged over q(z_i|x_i).
           The first fit starts p1 from the H1 codes p0 explains worst (the share initial_positive_share of them): one normal at
           their mean, or several at random ones of them. pi starts at initial_positive_share. So does a fit after p1 emptied (pi at its floor): early
           codes are poor, and an emptied p1 gets no responsibility, so EM alone never brings it back. With no positives, p1 just
           empties again.
           With positive_starts, EM also runs from the start above (when the fit was warm-started) and from positive_starts
           random ones (p1 at random H1 codes among the fifth p0 explains worst), and the fit with the highest objective is kept.
           EM ends in different local optima from different starts, and some of them lose the positives.
        Each sample enters through its q(z|x) = N(mean, var): its expected sufficient statistics are mean and (mean - m)^2 + var.
        All H1 samples are treated the same, so this is a symmetric function of the H1 samples.
        '''
        device = self.null_means.device
        h0_mean, h0_var, h1_mean, h1_var = h0_mean.to(device), h0_var.to(device), h1_mean.to(device), h1_var.to(device)
        a, b = self.positive_share_prior
        if not self.prior_fitted:
            self.null_means.copy_(h0_mean[torch.randperm(len(h0_mean))[:len(self.null_means)]]) # Random H0 codes
            self.null_vars.copy_(h0_mean.var(0).expand_as(self.null_vars))
            self.prior_fitted.fill_(True)
        for _ in range(iterations):
            responsibility = torch.softmax(self.null_component_log_densities(h0_mean, h0_var), dim=-1) # (samples, components)
            totals = responsibility.sum(0)
            weights = responsibility / totals.clamp_min(1e-12)
            self.null_weights.copy_((totals / len(h0_mean)).clamp_min(1e-6))
            self.null_means.copy_(weights.T @ h0_mean)
            self.null_vars.copy_((weights.T @ h0_var + weights.T @ h0_mean ** 2 - self.null_means ** 2).clamp_min(MIN_VAR))

        if not fit_positive:
            self.positive_share_history.append(self.positive_share.item())
            return
        null_order = self.null_log_density(h1_mean, h1_var).argsort() # H1 samples, from the worst explained by p0
        worst = null_order[:max(2, int(len(h1_mean) * self.initial_positive_share))]
        surprising, surprising_var = h1_mean[worst], h1_mean[worst].var(0) + h1_var[worst].mean(0)
        warm_started = bool(self.positive_share > MIN_POSITIVE_SHARE)
        if not warm_started: # First fit (pi starts at 0), or p1 emptied in the last one: restart it
            if len(self.positive_means) == 1:
                self.positive_means.copy_(surprising.mean(0, keepdim=True))
            else:
                self.positive_means.copy_(surprising[torch.randperm(len(surprising))[:len(self.positive_means)]])
            self.positive_vars.copy_(surprising_var.clamp_min(MIN_VAR).expand_as(self.positive_vars))
            self.positive_weights.fill_(1 / len(self.positive_weights))
            self.positive_share.fill_(self.initial_positive_share)
        self.fit_positive_component(h1_mean, h1_var, iterations)
        if positive_starts > 0:
            best, best_objective = self.positive_state(), self.positive_objective(h1_mean, h1_var)
            # Its own random numbers (seeded by the fit's number), so the global ones, and so training, are untouched
            generator = torch.Generator(device='cpu').manual_seed(len(self.positive_share_history))
            pool = h1_mean[null_order[:max(len(self.positive_means), len(h1_mean) // 5)]]
            starts = [surprising.mean(0, keepdim=True).expand_as(self.positive_means)] if warm_started else []
            starts += [pool[torch.randperm(len(pool), generator=generator)[:len(self.positive_means)].to(pool.device)]
                       for _ in range(positive_starts)]
            for start in starts:
                self.positive_means.copy_(start)
                self.positive_vars.copy_(surprising_var.clamp_min(MIN_VAR).expand_as(self.positive_vars))
                self.positive_weights.fill_(1 / len(self.positive_weights))
                self.positive_share.fill_(self.initial_positive_share)
                self.fit_positive_component(h1_mean, h1_var, iterations)
                objective = self.positive_objective(h1_mean, h1_var)
                if objective > best_objective:
                    best, best_objective = self.positive_state(), objective
            for buffer, value in zip((self.positive_means, self.positive_vars, self.positive_weights, self.positive_share), best):
                buffer.copy_(value)
        self.positive_share_history.append(self.positive_share.item())

    def positive_state(self) -> tuple[torch.Tensor, ...]:
        '''Copies of p1's and pi's buffers.'''
        return tuple(buffer.clone() for buffer in (self.positive_means, self.positive_vars, self.positive_weights, self.positive_share))

    def positive_objective(self, h1_mean: torch.Tensor, h1_var: torch.Tensor) -> float:
        '''The objective of fit_positive_component: sum_i log((1 - pi) p0_i + pi p1_i) + log Beta(pi; a, b) (up to a constant).'''
        a, b = self.positive_share_prior
        log_mixture = torch.logsumexp(torch.stack((self.null_log_density(h1_mean, h1_var) + torch.log1p(-self.positive_share),
                                                   self.positive_log_density(h1_mean, h1_var) + self.positive_share.log())), dim=0)
        return (log_mixture.sum() + (a - 1) * self.positive_share.log() + (b - 1) * torch.log1p(-self.positive_share)).item()

    def fit_positive_component(self, h1_mean: torch.Tensor, h1_var: torch.Tensor, iterations: int) -> None:
        '''EM iterations of p1 and pi (see fit_prior), from their current values, with p0 fixed.'''
        a, b = self.positive_share_prior
        for _ in range(iterations):
            # E step: responsibilities of the null component and of each of p1's normals
            log_terms = torch.cat(((self.null_log_density(h1_mean, h1_var) + torch.log1p(-self.positive_share)).unsqueeze(-1),
                                   self.positive_component_log_densities(h1_mean, h1_var) + self.positive_share.log()), dim=-1)
            responsibility = torch.softmax(log_terms, dim=-1)[:, 1:] # (samples, positive components)
            totals = responsibility.sum(0)
            total = totals.sum()
            self.positive_share.copy_(((total + a - 1) / (len(h1_mean) + a + b - 2)).clamp(MIN_POSITIVE_SHARE, 1 - 1e-6)) # M step (MAP for pi)
            if total < 1e-6:
                break # No H1 sample is left in p1: pi is at its floor, and p1 restarts in the next fit
            if self.positive_distribution == 'student_t':
                # The t's EM: each sample's latent scale weight u_i = (nu + d) / (nu + delta_i), with delta_i its Mahalanobis distance
                # (scale plus encoder variance); weighted mean, and scale from the weighted squared deviations plus the encoder variance
                scale = self.positive_vars[0] + h1_var
                u = (self.positive_dof + h1_mean.shape[-1]) / (self.positive_dof + ((h1_mean - self.positive_means[0]) ** 2 / scale).sum(-1))
                r = responsibility[:, 0]
                self.positive_means.copy_(((r * u) @ h1_mean / (r * u).sum()).unsqueeze(0))
                deviation = (r * u) @ ((h1_mean - self.positive_means[0]) ** 2) + r @ h1_var
                self.positive_vars.copy_((deviation / total).clamp_min(MIN_VAR).unsqueeze(0))
                continue
            weights = responsibility / totals.clamp_min(1e-12)
            self.positive_weights.copy_((totals / total).clamp_min(1e-6))
            self.positive_means.copy_(weights.T @ h1_mean)
            self.positive_vars.copy_((weights.T @ h1_var + weights.T @ h1_mean ** 2 - self.positive_means ** 2).clamp_min(MIN_VAR))


@torch.no_grad()
def get_elbos(model: MixturePriorVAE, data: torch.Tensor, samples: int = 16, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    '''
    Each sample's ELBO, E_q[log p(x|z) + log prior(z) - log q(z|x)], under the mixture prior and under p0 alone (the null-only
    model), estimated with the same samples of z for both, in eval mode. Draws from its own generator, so the global random numbers
    are untouched. Returns (mixture ELBOs, null-only ELBOs).
    '''
    model.eval()
    generator = torch.Generator(device='cpu').manual_seed(seed)
    mixture_elbos, null_elbos = [], []
    for batch in data.split(common.get_scoring_batch_size()):
        x = batch.to(common.DEVICE)
        mean, logvar = model.encode(x)
        std = (0.5 * logvar).exp()
        z = mean.unsqueeze(0) + torch.randn((samples, *mean.shape), generator=generator).to(mean.device) * std.unsqueeze(0)
        x_hat = model.decoder(z.flatten(0, 1)).view(samples, len(x), -1)
        log_likelihood = -nn.functional.binary_cross_entropy(x_hat, x.view(1, len(x), -1).expand_as(x_hat), reduction='none').sum(-1)
        log_q = log_normal(z, mean, logvar.exp())
        log_null = model.null_log_density(z)
        log_mixture = torch.logsumexp(torch.stack((log_null + torch.log1p(-model.positive_share),
                                                   model.positive_log_density(z) + model.positive_share.log())), dim=0)
        mixture_elbos.append((log_likelihood + log_mixture - log_q).mean(0).cpu())
        null_elbos.append((log_likelihood + log_null - log_q).mean(0).cpu())
    return torch.cat(mixture_elbos), torch.cat(null_elbos)


@torch.no_grad()
def get_posteriors(model: MixturePriorVAE, data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    '''The means and variances of q(z|x) of the samples, in eval mode, in batches.'''
    model.eval()
    means, logvars = zip(*[model.encode(batch.to(common.DEVICE)) for batch in data.split(common.get_scoring_batch_size())])
    return torch.cat(means), torch.cat(logvars).exp()


def train_mixture_vae(model: MixturePriorVAE, h0h1_loader: DataLoader[Sample], h0_data: torch.Tensor, h1_data: torch.Tensor,
                      epochs: int = 10, warmup_epochs: int = 0, positive_starts: int = 0) -> tuple[MixturePriorVAE, Optimizer, int]:
    '''
    Trains a MixturePriorVAE: an epoch of gradient steps on model.loss (as train_VAE), then an EM fit of the prior to the codes of
    the H0 samples (h0_data) and of all the H1 samples (h1_data), and so on. During the first warmup_epochs epochs only p0 is
    fitted (pi = 0, so H1 is scored against p0 alone), so p1 first starts from better codes. positive_starts is passed to fit_prior.
    Returns the model, its optimizer and
    the number of epochs, as train_VAE.
    '''
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for x, label in h0h1_loader:
            x = x.to(common.DEVICE)
            x_hat, mean, logvar = model(x)
            loss = model.loss(x_hat, x, mean, logvar, label)
            train_loss += loss.item()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.fit_prior(*get_posteriors(model, h0_data), *get_posteriors(model, h1_data), fit_positive=epoch >= warmup_epochs,
                        positive_starts=positive_starts)
        print(f'Mixture VAE epoch {epoch}: average loss: {train_loss / len(h0h1_loader.dataset):.4f}, '  # type: ignore[arg-type]
              f'pi = {model.positive_share.item():.4f}', flush=True)
    return model, optimizer, epochs


class MixtureResponsibilityScoreModel():
    '''
    Scores samples by their posterior log-odds of belonging to the positive component of a MixturePriorVAE. The log-odds rank the
    same as the responsibility P(p1 | x), without the ties that rounding the responsibility to 1 would cause.
    '''
    def __init__(self, vae: MixturePriorVAE) -> None:
        self.vae = vae

    def __call__(self, value: torch.Tensor) -> ScoreOutput:
        mean, logvar = self.vae.encode(value)
        log_odds = self.vae.positive_log_odds(mean, logvar.exp()).detach().cpu().double()
        # A 0s column first, to stand for the probability of the "null" class (same as the other score models)
        return None, torch.stack((torch.zeros_like(log_odds), log_odds), dim=1)

    def eval(self) -> Any:
        return self.vae.eval()
