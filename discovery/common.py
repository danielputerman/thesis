import torch

DEVICE: torch.device = torch.device("cpu") # No point in using MPS for now :( See https://github.com/pytorch/pytorch/issues/77799
IMAGE_SIZE: int = 28 # Original MNIST image size (width and height)
LATENT_DIM: int = 5 # VAE latent space dimension
DATA_ROOT: str = './data' # Where MNIST / Fashion-MNIST are downloaded to. Read at call time, so it can be overridden (see run_experiments.py)
