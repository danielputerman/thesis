'''
Neural networks and score models.

Score models are called on a batch of samples and return (logits, probabilities), where probabilities is a tensor of
pairs (p(0), p(1)) - or (0, score) for the non-probabilistic ones. This is the interface perform_knockoffs expects.
'''
from typing import Any, Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.neighbors import KNeighborsClassifier
from torch.distributions.multivariate_normal import MultivariateNormal

from . import common
from .common import LATENT_DIM

# (logits, probabilities): probabilities is an (n, 2) tensor of (p(0), p(1)) pairs. logits is None for the non-trained score models.
ScoreOutput = tuple[torch.Tensor | None, torch.Tensor]


class ScoreModel(Protocol):
    '''What perform_knockoffs expects: called on a batch of samples, returns ScoreOutput, and can be put in eval mode.'''
    def __call__(self, x: torch.Tensor, /) -> ScoreOutput: ...
    def eval(self) -> Any: ...


## Classifiers

class LeNet5(nn.Module):
    '''
    Used as the supervised CNN benchmark. The last convolution's feature maps are averaged into one value per channel, so any image
    size works. At 28x28 they're already 1x1, so this is the original LeNet5.
    '''

    def __init__(self, n_classes: int) -> None:

        super(LeNet5, self).__init__()

        self.feature_extractor = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, stride=1, padding=2), # padding=2 makes the 28x28 images 32x32, which LeNet5 expects
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2),
            nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5, stride=1),
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2),
            nn.Conv2d(in_channels=16, out_channels=120, kernel_size=5, stride=1),
            nn.Tanh(),
            nn.AdaptiveAvgPool2d(1), # Has no weights, so checkpoints of the original LeNet5 still load
        )

        self.classifier = nn.Sequential(
            nn.Linear(in_features=120, out_features=84),
            nn.Tanh(),
            nn.Linear(in_features=84, out_features=n_classes)
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.feature_extractor(x)
        x = torch.flatten(x, 1)
        logits = self.classifier(x)
        probabilities = F.softmax(logits, dim=1)
        return logits, probabilities


def adadetect_head(in_features: int) -> nn.Sequential:
    '''The original AdaDetect CNN's fully connected layers (BinaryConvNet.fc): in_features -> 128 -> 128 -> one logit.'''
    return nn.Sequential(
        nn.Linear(in_features, 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        nn.Linear(128, 1))


class BinaryConvNet(nn.Module):
    '''
    The original AdaDetect CNN, as implemented by the AdaDetect team in https://github.com/arianemarandon/adadetect/blob/main/mnist.ipynb
    For other image sizes, only the input size of the first fully connected layer changes (64 x 4 x 4 at 28x28).
    '''
    def __init__(self, in_channels: int, image_size: int | None = None) -> None:
        super(BinaryConvNet, self).__init__()
        image_size = image_size or common.IMAGE_SIZE
        side = ((image_size - 4) // 2 - 4) // 2 # Feature map side after the conv/pool layers: 28 -> 4, 64 -> 13
        self.dim_target=1

        self.layer1 = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3),
            nn.BatchNorm2d(16),
            nn.ReLU())

        self.layer2 = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.layer3 = nn.Sequential(
            nn.Conv2d(16, 64, kernel_size=3),
            nn.BatchNorm2d(64),
            nn.ReLU())

        self.layer4 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3),
            nn.BatchNorm2d(64),
            nn.ReLU())

        self.layer5 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.fc = adadetect_head(64 * side * side)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class BinaryConvNetScoreModel(nn.Module):
    '''
    Wraps BinaryConvNet (single logit output) so it returns (logits, probabilities) like LeNet5, where probabilities
    is a tensor of pairs (p(0), p(1)). This is what perform_knockoffs expects.
    '''
    def __init__(self, in_channels: int = 1, image_size: int | None = None) -> None:
        super(BinaryConvNetScoreModel, self).__init__()
        self.net = BinaryConvNet(in_channels, image_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.net(x)
        p1 = torch.sigmoid(logits) # Same as the original predict_proba()
        return logits, torch.cat((1-p1, p1), dim=1)


## VAE

class VAEFC(nn.Module):
    '''
    A fully-connected variational autoencoder (as opposed to convolution-based) used as generative model for MNIST,
    and as the latent space for VAE Detect.
    '''

    def __init__(self, image_size: int | None = None) -> None:
        super().__init__()
        self.image_size = image_size or common.IMAGE_SIZE
        self.encoder = nn.Sequential(
            nn.Linear(self.image_size * self.image_size, 400),
            nn.ReLU(),
            nn.Linear(400, 400),
            nn.ReLU(),
            nn.Linear(400, LATENT_DIM * 2)
        )

        self.decoder = nn.Sequential(
            nn.Linear(LATENT_DIM, 400),
            nn.ReLU(),
            nn.Linear(400, 400),
            nn.ReLU(),
            nn.Linear(400, self.image_size * self.image_size),
            nn.Sigmoid(),
        )

    def reparameterise(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = logvar.mul(0.5).exp_()
            eps = std.new_empty(std.size()).normal_()
            return eps.mul_(std).add_(mu)
        else:
            return mu

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu_logvar = self.encoder(x.view(-1, self.image_size * self.image_size)).view(-1, 2, LATENT_DIM)
        mu = mu_logvar[:, 0, :]
        logvar = mu_logvar[:, 1, :]
        z = self.reparameterise(mu, logvar)
        return self.decoder(z), mu, logvar


class ConvAE(nn.Module):
    '''
    A convolutional (deterministic) autoencoder, as an alternative latent space for VAE Detect. Convolutions see local structure
    (edges, collars, buttons), which a fully-connected encoder ignores. No KL term, so all latent dimensions are used.
    forward() has the same outputs as VAEFC (x_hat, code, logvar), with logvar=0, so train_VAE / get_VAE_codes_for_samples work unchanged.
    '''

    def __init__(self, latent_dim: int | None = None, image_size: int | None = None) -> None:
        super().__init__()
        latent_dim = latent_dim or LATENT_DIM
        self.image_size = image_size or common.IMAGE_SIZE
        assert self.image_size % 4 == 0, F"ConvAE needs an image size divisible by 4 (got {self.image_size})"
        side = self.image_size // 4 # Feature map side after two stride-2 convolutions: 28 -> 7, 64 -> 16
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),  # 28x28 -> 14x14
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), # 14x14 -> 7x7
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * side * side, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64 * side * side),
            nn.ReLU(),
            nn.Unflatten(1, (64, side, side)),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1), # 7x7 -> 14x14
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1),  # 14x14 -> 28x28
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encoder(x.view(-1, 1, self.image_size, self.image_size))
        x_hat = self.decoder(z).view(-1, self.image_size * self.image_size) # Flattened, same as VAEFC
        return x_hat, z, torch.zeros_like(z)


## Score models which are not trained classifiers

class LatentKNNScoreModel():
    '''
    VAE Detect score model.
    Scores samples by P(H1|z): the share of H1 samples among their nearest neighbours in the VAE latent space, out of a kNN classifier
    fitted on H0 (label 0) vs H1 (label 1) codes. P(H1|z) ranks samples the same as the likelihood ratio f1(z)/f0(z).
    '''
    def __init__(self, vae: nn.Module, knn: KNeighborsClassifier) -> None:
        self.vae = vae
        self.knn = knn

    def __call__(self, value: torch.Tensor) -> ScoreOutput:
        _, mu, _ = self.vae(value) # The code (mean) - works for both VAEFC (in eval mode z=mu) and ConvAE
        p_h1 = torch.from_numpy(self.knn.predict_proba(mu.detach().cpu().numpy())[:, 1])
        # We need a 0s "column as the first col to represent the probability of the "null" class (same as LeNet result)
        return None, torch.stack((torch.zeros_like(p_h1), p_h1), dim=1)

    def eval(self) -> None:
        self.vae.eval()


class LikelihoodRatioModel():
    '''
    The oracle benchmark for generated data: the log likelihood ratio of the (known) generating normals, applied to the generator VAE codes.
    '''
    def __init__(self, null_mv: MultivariateNormal, positive_mv: MultivariateNormal) -> None:
        self.null_mv = null_mv
        self.positive_mv = positive_mv

    def __call__(self, value: torch.Tensor) -> ScoreOutput:
        llr = self.positive_mv.log_prob(value) - self.null_mv.log_prob(value)
        # We need a 0s "column as the first col to represent the probability of the "null" class (same as LeNet result)
        llr_0_padded_right = torch.stack((torch.zeros(llr.view(-1,1).shape[0]).view(-1,1),llr.view(-1,1)), dim=1).squeeze()
        return None, llr_0_padded_right

    def eval(self) -> None:
        pass
