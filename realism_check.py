'''
How realistic are generated images? Compares a run's generated test set to real Fashion-MNIST T-shirts (0) and shirts (6).
Usage: python realism_check.py results/generated-sparse [<run_dir> ...]   (every run in each directory that has a .pt checkpoint)

Checks:
  A. A pixel logistic regression trained on real T-shirts vs shirts: AUC on the real test split, and on the generated test set
     (generating labels). Similar AUCs mean the generated classes differ the way real ones do.
  B. Real vs generated discriminator (pixel logistic regression, 5-fold CV AUC; 0.5 = indistinguishable): generated vs real test
     images, the generator's reconstructions of real test images vs real ones (the decoder's blur alone), and generated vs
     reconstructions (what the latent sampling adds beyond blur).
  C. Nearest real training image (L2): distance and whether its label matches, for generated, reconstructed and real test images.
  D. The oracle (exact LR of the generating normals) applied to the encoder means of real test images: how separable the real classes
     are in the generator's latent space, against the oracle's AUC on generated data.
  E. Image statistics: mean pixel, per-image pixel std, mean absolute gradient (sharpness).
'''
import argparse
import glob
import os

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import NearestNeighbors
from torchvision import datasets

from discovery import common
from discovery.models import VAEFC

NULL, POSITIVE = 0, 6


def load_real(train: bool) -> tuple[np.ndarray, np.ndarray]:
    ds = datasets.FashionMNIST(common.DATA_ROOT, train=train, download=False)
    keep = (ds.targets == NULL) | (ds.targets == POSITIVE)
    x = ds.data[keep].float().div(255).view(-1, 28 * 28).numpy()
    y = (ds.targets[keep] == POSITIVE).int().numpy()
    return x, y


def results_row(run_dir: str, experiment_id: str) -> pd.Series:
    for path in glob.glob(os.path.join(run_dir, 'results*.csv')):
        df = pd.read_csv(path, sep=r',\s*', engine='python')
        df.columns = df.columns.str.strip()
        row = df[df['experiment_id'].astype(str).str.strip() == experiment_id]
        if len(row):
            return row.iloc[0]
    raise KeyError(experiment_id)


def stats(x: np.ndarray) -> dict[str, float]:
    images = x.reshape(-1, 28, 28)
    gradient = np.abs(np.diff(images, axis=1)).mean() + np.abs(np.diff(images, axis=2)).mean()
    return dict(mean=float(x.mean()), std=float(x.std(axis=1).mean()), grad=float(gradient))


def discriminator_auc(a: np.ndarray, b: np.ndarray, seed: int = 0) -> float:
    n = min(len(a), len(b))
    rng = np.random.default_rng(seed)
    a, b = a[rng.permutation(len(a))[:n]], b[rng.permutation(len(b))[:n]]
    x, y = np.concatenate((a, b)), np.concatenate((np.zeros(n), np.ones(n)))
    p = cross_val_predict(LogisticRegression(max_iter=2000, C=1.0), x, y, cv=5, method='predict_proba')[:, 1]
    return float(roc_auc_score(y, p))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_dirs', nargs='+', help='Results directories of generated-data runs')
    parser.add_argument('--data-root', default='./data', help='Where Fashion-MNIST is')
    parser.add_argument('--output', default='results/generated-realism.csv', help='Where the table (a row per run) is saved')
    args = parser.parse_args()
    common.DATA_ROOT = os.path.abspath(args.data_root)
    torch.set_num_threads(1)
    common.IMAGE_SIZE = 28
    real_train_x, real_train_y = load_real(True)
    real_test_x, real_test_y = load_real(False)
    real_clf = LogisticRegression(max_iter=3000, C=0.1).fit(real_train_x, real_train_y)
    nn_index = NearestNeighbors(n_neighbors=1).fit(real_train_x)
    real_auc = roc_auc_score(real_test_y, real_clf.predict_proba(real_test_x)[:, 1])
    real_nn_dist, real_nn_idx = nn_index.kneighbors(real_test_x)
    print(F"real test: classifier AUC {real_auc:.3f}, NN dist {real_nn_dist.mean():.2f}, NN label match "
          F"{(real_train_y[real_nn_idx[:, 0]] == real_test_y).mean():.3f}, stats {stats(real_test_x)}")
    print(F"real test T-shirts stats {stats(real_test_x[real_test_y == 0])}, shirts {stats(real_test_x[real_test_y == 1])}")

    rows = []
    for run_dir in args.run_dirs:
        for checkpoint in sorted(glob.glob(os.path.join(run_dir, '*.pt'))):
            experiment_id = os.path.basename(checkpoint)[:-3]
            state = torch.load(checkpoint, weights_only=False)
            vae = VAEFC(28)
            vae.load_state_dict(state['generator_vae_model_state_dict'])
            vae.eval()
            null_mv, positive_mv = state['benchmark_lr_null_mv'], state['benchmark_lr_positive_mv']
            # The H1 set's codes (calibration nulls, then the shuffled test set), in the oracle score file's index order, which has the truth
            h1_codes = torch.tensor(np.loadtxt(F"{run_dir}/{experiment_id}-generator-h1-codes.csv", delimiter=','), dtype=torch.float32)
            oracle_file = pd.read_csv(F"{run_dir}/{experiment_id}-benchmark-lr-scores.csv", index_col=0).sort_index()
            assert len(oracle_file) == len(h1_codes)
            test = (oracle_file['is_test'] == 1).values
            codes, labels = h1_codes[test], oracle_file['truth'].values[test].astype(int)
            assert labels.sum() == int(float(results_row(run_dir, experiment_id)['Positive Sample Size']))
            with torch.no_grad(): # The saved codes (6 decimals) give the saved oracle scores
                rescored = (state['benchmark_lr_positive_mv'].log_prob(h1_codes) - state['benchmark_lr_null_mv'].log_prob(h1_codes)).numpy()
            max_score_error = float(np.abs(rescored - oracle_file['score'].values).max())
            with torch.no_grad():
                generated = vae.decoder(codes).numpy()
                mu = vae.encoder(torch.tensor(real_test_x)).view(-1, 2, common.LATENT_DIM)[:, 0, :]
                reconstructed = vae.decoder(mu).numpy()
                oracle_real = (positive_mv.log_prob(mu) - null_mv.log_prob(mu)).numpy()
                oracle_generated = (positive_mv.log_prob(codes) - null_mv.log_prob(codes)).numpy()
            generated_auc = roc_auc_score(labels, real_clf.predict_proba(generated)[:, 1])
            reconstructed_auc = roc_auc_score(real_test_y, real_clf.predict_proba(reconstructed)[:, 1])
            gen_dist, gen_idx = nn_index.kneighbors(generated)
            rec_dist, rec_idx = nn_index.kneighbors(reconstructed)
            row = dict(run=experiment_id, setting=os.path.basename(run_dir.rstrip('/')), test_nulls=int((labels == 0).sum()), test_positives=int(labels.sum()),
                       max_oracle_rescore_error=max_score_error,
                       clf_auc_real=real_auc, clf_auc_generated=generated_auc, clf_auc_reconstructed=reconstructed_auc,
                       disc_gen_vs_real=discriminator_auc(generated, real_test_x),
                       disc_rec_vs_real=discriminator_auc(reconstructed, real_test_x),
                       disc_gen_vs_rec=discriminator_auc(generated, reconstructed),
                       nn_dist_real=real_nn_dist.mean(), nn_dist_generated=gen_dist.mean(), nn_dist_reconstructed=rec_dist.mean(),
                       nn_match_generated=(real_train_y[gen_idx[:, 0]] == labels).mean(),
                       nn_match_reconstructed=(real_train_y[rec_idx[:, 0]] == real_test_y).mean(),
                       oracle_auc_generated=roc_auc_score(labels, oracle_generated), oracle_auc_real_codes=roc_auc_score(real_test_y, oracle_real),
                       **{F"gen_{k}": v for k, v in stats(generated).items()}, **{F"rec_{k}": v for k, v in stats(reconstructed).items()})
            rows.append(row)
            print(pd.Series(row).to_string(), '\n', flush=True)
    if rows:
        table = pd.DataFrame(rows)
        table.to_csv(args.output, index=False)
        pd.set_option('display.width', 250)
        print(table.drop(columns=['run']).groupby('setting').mean().round(3).T.to_string())


if __name__ == '__main__':
    main()
