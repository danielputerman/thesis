'''
Training loops for the classifiers and the VAE, and the VAE losses.

NOTE: model construction draws from the global torch RNG (weight init), and so does every iteration over a DataLoader.
Keep the order of calls as is, or earlier results won't be reproducible.
'''
from typing import Any, Callable, TypeVar

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from . import common
from .data import Sample
from .models import BinaryConvNetScoreModel, LeNet5

# (model, optimizer, num_epochs, (train_losses, validation_losses))
TrainingResult = tuple[nn.Module, Optimizer, int, tuple[list[float], list[float]]]
# A VAE / autoencoder loss: (x_hat, x, mu, logvar, labels) -> loss
VAELoss = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
LatentModel = TypeVar('LatentModel', bound=nn.Module) # train_VAE returns the same model type it gets


## Classifiers

def run_single_epoch(loader: DataLoader[Sample], criterion: nn.Module, model: nn.Module, optimizer: Optimizer,
                     normalize_input_fn: Callable[[torch.Tensor], torch.Tensor], normalize_labels_fn: Callable[[torch.Tensor], torch.Tensor],
                     positive_class: int = 1, train: bool = True) -> tuple[nn.Module, Optimizer, float]:
    '''
    A single epoch for the training / validation loop.

    Returns: A tuple of (model, optimizer, avg_batch_loss_for_epoch)
    '''

    model.train() if train else model.eval()

    running_loss = 0.0

    # TODO create a conditional "with" block for torch.no_grad (the loop should be inside)

    # Each iteration gets a batch from the loader
    for X, Y_true in loader:
        X = normalize_input_fn(X) # Normalizing the input if necessary
        X = X.to(common.DEVICE)
        Y_true = normalize_labels_fn(Y_true)
        Y_true = Y_true.to(common.DEVICE)

        optimizer.zero_grad() if train else None

        # Forward pass
        Y_logits, Y_prob = model(X)
        batch_loss = criterion(Y_logits, Y_true) # we use the logits as the parameter since "CELoss already pefroms softmax internally.
        running_loss += batch_loss.item() * X.size(0) # X.size(0) is the size of the BATCH, not the image.
                                                # The multiplication is required later for calculating the avg loss of the epoch step.

        # Backward pass, only required in training the model
        if train:
            batch_loss.backward()
            optimizer.step()

    avg_batch_loss_for_epoch = running_loss / len(loader.dataset) # type: ignore[arg-type] # our datasets all have __len__
    return model, optimizer, avg_batch_loss_for_epoch


def run_loop(train_loader: DataLoader[Sample], validation_loader: DataLoader[Sample] | None, criterion: nn.Module, model: nn.Module,
             optimizer: Optimizer, positive_class: int = 1, num_epochs: int = 10,
             normalize_input_fn: Callable[[torch.Tensor], torch.Tensor] = lambda x: x,
             normalize_labels_fn: Callable[[torch.Tensor], torch.Tensor] = lambda y: y, print_every: int = 1) -> TrainingResult:

    # Objects for storing metrics
    train_losses: list[float] = []
    validation_losses: list[float] = []

    for epoch in range(num_epochs):
        # Training the model
        _, _, train_loss = run_single_epoch(train_loader, criterion, model, optimizer, normalize_input_fn, normalize_labels_fn, positive_class)
        train_losses.append(train_loss)

        # No need for validation when working with a score model
        validation_losses.append(0)

    return model, optimizer, num_epochs, (train_losses, validation_losses)


def get_trained_model(train_loader: DataLoader[Sample], test_loader: DataLoader[Sample] | None, num_epochs: int = 20) -> TrainingResult:
    '''
    Trains the supervised CNN benchmark (LeNet5).

    Returns: (model, optimizer, num_epochs, (train_losses, validation_losses))
    '''
    LEARNING_RATE = 1e-3
    N_CLASSES = 2

    model = nn.DataParallel(LeNet5(N_CLASSES)).to(common.DEVICE) # We create the model from scratch for each experiment
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    return run_loop(train_loader, test_loader, criterion, model, optimizer, num_epochs=num_epochs) # No normalization needed: ToTensor() already scales the images to [0,1]


def get_trained_adadetect_model(train_loader: DataLoader[Sample], num_epochs: int = 10, model: nn.Module | None = None,
                                batch_end: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
                                param_groups: list[dict[str, Any]] | None = None) -> TrainingResult:
    '''
    Trains the original AdaDetect CNN the same way as the original NNClassifier.fit() (https://github.com/arianemarandon/adadetect/blob/main/mnist.ipynb):
    BCEWithLogitsLoss, Adam with lr=1e-3, 10 epochs, no validation/early stopping (val_dataset=None in the original).

    Parameters:
        model: Another classifier to train with the same recipe (it must return (logits, probabilities), like BinaryConvNetScoreModel,
               and be on common.DEVICE). Default: a new BinaryConvNetScoreModel. Only parameters with requires_grad are updated.
        batch_end: Called after each training step with the batch's (detached) logits and labels, e.g. to track training accuracy.
        param_groups: Adam parameter groups in place of model.parameters(), e.g. a lower learning rate for a pretrained part
                      (groups without an 'lr' use the recipe's).

    Returns: Same as get_trained_model: (model, optimizer, num_epochs, (train_losses, validation_losses))
    '''
    LEARNING_RATE = 1e-3

    if model is None:
        model = BinaryConvNetScoreModel(in_channels=1).to(common.DEVICE) # We create the model from scratch for each experiment
    optimizer = torch.optim.Adam(model.parameters() if param_groups is None else param_groups, lr=LEARNING_RATE)
    criterion = nn.BCEWithLogitsLoss()

    train_losses: list[float] = []
    validation_losses: list[float] = []
    for epoch in range(num_epochs):
        running_loss = 0.0
        for X, Y_true in train_loader:
            model.train()
            X = X.to(common.DEVICE)
            Y_true = Y_true.float().unsqueeze(-1).to(common.DEVICE)
            Y_logits, _ = model(X)
            batch_loss = criterion(Y_logits, Y_true)
            batch_loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            running_loss += batch_loss.item() * X.size(0)
            if batch_end is not None:
                batch_end(Y_logits.detach(), Y_true)
        train_losses.append(running_loss / len(train_loader.dataset)) # type: ignore[arg-type] # our datasets all have __len__
        validation_losses.append(0) # No validation, same as the original

    return model, optimizer, num_epochs, (train_losses, validation_losses)


## VAE

def vae_loss_for_single_element_batch(x_hat: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor, y: torch.Tensor,
                                      β: float = 3, null_label: int = 4) -> torch.Tensor:
    '''
    'Dynamic' loss: this function changes based on the type of MNIST digit. This forces the VAE to place each digit near the mean we want, effectively
    creating a mixture model of normals. Used for the generator VAE (generated data only).

    IMPORTANT: THIS WILL ONLY WORK WITH BATCH_SIZE=1 because otherwise the loss will be averaged, requiring a lot more epochs to get the means we want.
    '''
    base_loss = nn.functional.binary_cross_entropy(
        x_hat, x.view(x_hat.shape), reduction='sum' # x flattened, like x_hat
    )

    # KLD(p,q) = KL(N(m1,s1), N(m2,s2)) = log(std2/std1) + (s1 + ((m1-m2)^2))/(2*s2) - 1/2    , where s is VARIANCE (not STD), std1=sqrt(s1)
    if y[0]==null_label:
        KLD = 0.5 * torch.sum(logvar.exp() - logvar + (mu-1).pow(2) -1)
    else:
        KLD = 0.5 * torch.sum(logvar.exp() - logvar + (mu+1).pow(2) -1)
    return base_loss + β * KLD


def standard_vae_loss(x_hat: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor, y: torch.Tensor | None = None,
                      β: float = 1) -> torch.Tensor:
    '''
    Basic VAE binary-cross-entropy loss, summed over the mini-batch. Used for VAE Detect.
    '''
    base_loss = nn.functional.binary_cross_entropy(
        x_hat, x.view(x_hat.shape), reduction='sum' # x flattened, like x_hat
    )

    KLD = 0.5 * torch.sum(logvar.exp() - logvar - 1 + mu.pow(2))

    return base_loss + β * KLD


def autoencoder_loss(x_hat: torch.Tensor, x: torch.Tensor, mu: torch.Tensor | None = None, logvar: torch.Tensor | None = None,
                     y: torch.Tensor | None = None) -> torch.Tensor:
    '''
    Reconstruction-only (binary cross-entropy) loss, summed over the mini-batch, for a deterministic autoencoder (ConvAE).
    Same signature as the VAE losses, so it works with train_VAE.
    '''
    return nn.functional.binary_cross_entropy(x_hat, x.view(x_hat.shape), reduction='sum') # x flattened, like x_hat


def train_VAE(vae: LatentModel, train_loader: DataLoader[Sample], vae_criterion: VAELoss, epochs: int = 10) -> tuple[LatentModel, Optimizer, int]:

    learning_rate = 1e-3

    vae_optimizer = torch.optim.Adam(
        vae.parameters(),
        lr=learning_rate,
    )

    for epoch in range(epochs):
        vae.train()
        train_loss = 0.0
        for x, label in train_loader:
            x = x.to(common.DEVICE)
            # ===================forward=====================
            x_hat, mu, logvar = vae(x)
            loss = vae_criterion(x_hat, x, mu, logvar, label)
            train_loss += loss.item()
            # ===================backward====================
            vae_optimizer.zero_grad()
            loss.backward()
            vae_optimizer.step()
        # ===================log========================
        print(f'VAE epoch {epoch}: average loss: {train_loss / len(train_loader.dataset):.4f}', flush=True) # type: ignore[arg-type]
    return vae, vae_optimizer, epochs
