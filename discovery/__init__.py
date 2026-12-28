'''
FDR-controlled novelty detection experiments: AdaDetect, a supervised CNN benchmark, and VAE Detect
(a score over an autoencoder's latent space: hitting time to the known nulls by default, or a kNN classifier), on
MNIST / Fashion-MNIST, using knockoff counting.

Modules:
    common     - shared constants (device, image size, latent dimension)
    data       - datasets, data loading and the H0/H1 split used by AdaDetect
    models     - neural networks and score models
    training   - training loops and VAE losses
    vae        - VAE latent codes/stats and the generative (simulated) data path
    knockoffs  - knockoff counting and discovery rates
    graph      - graph scores over a latent space (hitting time, Fiedler vector, label spreading)
    experiment - a single discovery run (run_discovery) and the results CSV format
    null_probes - extra known nulls inside H1, to find and remove null variation the scores mistake for novelty
'''
