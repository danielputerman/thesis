import torch

DEVICE = torch.device("cpu") # No point in using MPS for now :( See https://github.com/pytorch/pytorch/issues/77799
IMAGE_SIZE = 28 # Original MNIST image size (width and height)
LATENT_DIM = 5 # VAE latent space dimension
DATA_ROOT = './data' # Where MNIST / Fashion-MNIST are downloaded to. Read at call time, so it can be overridden (see run_experiments.py)
