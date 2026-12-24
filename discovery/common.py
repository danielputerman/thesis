import torch

DEVICE: torch.device = torch.device("cpu") # Where models train and score. Read at call time, so it can be set at run time (see run_experiments.py --device)
IMAGE_SIZE: int = 28 # Image width and height. Read at call time, so it can be set at run time (see run_experiments.py --image-size)
LATENT_DIM: int = 5 # VAE latent space dimension
SCORING_PIXELS = 4096 * 28 * 28 # Pixels per batch when scoring or encoding many samples at once (4096 images at 28x28, 64 at 224x224)
DATA_ROOT: str = './data' # Where MNIST / Fashion-MNIST are downloaded to. Read at call time, so it can be overridden (see run_experiments.py)


def get_scoring_batch_size() -> int:
    '''How many images to score or encode at once, so memory stays the same at any image size. At 28x28, sets of up to 4096
    samples are done in one batch, as before.'''
    return max(1, SCORING_PIXELS // (IMAGE_SIZE * IMAGE_SIZE))
