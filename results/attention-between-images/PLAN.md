# Attention between images on the sparse setting: plan

Written before any discovery count, AUC or label use on T-shirts against Shirts.

## Setting
Fashion-MNIST, T-shirt (0) nulls, Shirt (6) positives. H0 1900; H1 = 1100 calibration nulls + 1000 test nulls + 100 positives. Alpha 0.1, this repository's knockoff counting. The network gets H0 and the pooled H1 only.

## Input
DINOv2-small CLS features as the attention-adadetect project extracts them (224, bicubic, ImageNet normalisation), 64-dim PCA whitening. Our earlier cache used bilinear resizing and CLS + mean patch tokens, so the features are extracted again.

## Versions
- **transfer-mixed** and **transfer-ref**: the project's saved checkpoints (relational, attending to H0 + H1; fixed metric, attending to H0 only), unchanged, with its PCA (64 CIFAR-100 classes).
- **retrained-mixed** and **retrained-ref**: the same architecture trained on simulated problems from Fashion-MNIST classes 1, 2, 3, 4, 5, 7, 8, 9. Each problem: one null class, one novel class, the sparse sizes, 10-200 novelties (uniform). PCA fitted on the training classes. The project's optimizer, schedule and 2000 steps.
  - Selection: 4 folds, each holding out 2 classes (2/4, 5/7, 1/3, 8/9), 20 problems per ordered held-out pair, 100 novelties. For mixed and for ref separately, the variant (relational or fixed metric) and the number of steps (12 checkpoints) with the highest TD averaged over folds; ties by AUC. Then training on all 8 classes for that number of steps.
  - Model seed 0 is the headline. Seeds 1 and 2 are a sensitivity check only.

## Seeds
0-9: sanity checks. 10-39: final, run once, after which nothing changes.

## Comparisons (paired by seed, 10-39)
- **Primary:** TD % of transfer-mixed and of retrained-mixed, each against ConvAE hitting time (sign-flip test; Holm over the two).
- Secondary: against DINOv2 hitting time, bags + hitting time, held-out-loss bags, supervised CNN and AdaDetect where saved; mixed against ref; partial AUC; FDR; seeds without discoveries.
- All-null check: H1 without its positives (m = 1000); the share of seeds with any discovery should be at most about 0.1.

The versions use different outside information, so they are reported apart: transfer uses CIFAR-100 labels; retrained uses the labels of 8 Fashion-MNIST classes. The baselines use neither (DINOv2 methods use DINOv2's pretraining; the supervised CNN uses T-shirt / Shirt labels).

## Changes
None so far.
