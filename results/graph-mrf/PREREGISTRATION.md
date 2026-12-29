# Graph MRF: settings fixed before any knockoff count or truth label was looked at

## Model
- Hidden label x_i in {0 null, 1 positive} per node of the H0 + H1 kNN graph (50 neighbours, `build_knn_graph`, the hitting-time weights w). H0 nodes are clamped to 0.
- P(x) is proportional to exp( sum_i theta_i x_i + J sum_(i,j) s_ij 1[x_i = x_j] ), with s_ij = w_ij / sqrt(d_i d_j).
- theta_i = logit(pi) + LLR_i.
- Inference: loopy belief propagation (sum-product, damping 0.5, started from uniform messages, until the largest message change is below 1e-8, at most 2000 sweeps). Score = the marginal log-odds (not the probability, so nothing saturates).

## Evidence (LLR and pi), without labels
1. Bag scorer = the pre-registered one of mil_bags.py (MLP, bag size 20, log-sum-exp).
2. Held-out scores: 5 membership folds of H0 and of H1 (mil_bags.py's). Each fold is scored by a model trained on the others, and standardized by the mean / sd of its held-out H0 scores.
3. Exponential tilt: f1(s) = f0(s) exp(a s + b), f0 = the empirical held-out H0 scores, b = -log mean_H0 exp(a s). (a, pi) maximize sum over held-out H1 scores of log(1 - pi + pi exp(a s + b)) + the log density of a Beta(1, 9) prior on pi. Grid: a in 0.25..4 (step 0.25; 4 because larger tilts are decided by a few H0 scores), pi in 0.01..0.6 (step 0.01).
4. The in-sample bag score (the headline of mil_bags.py) is mapped, rank by rank, onto the held-out H1 score distribution, and LLR = a s + b. So the evidence alone ranks exactly as the in-sample bag score.

## Coupling J
- Default: J = 4 (a node whose neighbours are all null loses about 4 in log-odds). Grid: 1, 2, 4, 8.
- Label-free rule, per seed: for each membership fold, unclamp the H0 nodes of the fold, give every free node its held-out evidence, run the model, and take the partial AUC (FPR <= 0.2) of the H1 nodes against the unclamped H0 nodes. Take the J with the best mean over folds, but leave the default only if the paired gain over it is above one standard error over the 5 folds.

## Scores
- Headline: `mrf-selected` (DINOv2 graph, bag evidence, J by the rule).
- Secondary: `mrf-default` (J = 4). `mrf-convae-selected` / `-default` (sparse only): ConvAE-code graph, same DINOv2 bag evidence, J by the same rule on that graph.
- Ablations: `graph-only` (LLR = 0, same pi and J as the headline), also on the ConvAE graph; `evidence-only` (= the in-sample bag score).
- Sensitivity only: every J of the grid. Not used to choose the headline.

## Comparisons, on the confirmation seeds (20-39 sparse, 20-29 medium and full), TD % paired by seed
- Primary: `mrf-selected` against bags + hitting time (pre-registered rank average) on medium and on full, and against ConvAE hitting time on sparse.
- Secondary: all other baselines, partial AUC in the FDR range, mean FDR.
- Seeds 0-9 are for development. Any change made after seeing them is listed below, before the confirmation.

## Changes after development

### Amendment 1: before any TD, FDR, AUC or label was looked at
Label-free diagnostics of seeds 0-9 (`diagnostics.csv` columns only) showed that the single exponential tilt hit its steepness cap (a = 4) in most seeds: it describes only the extreme tail, and gives the bulk of H1 a log-likelihood ratio near -10, which drowns the graph. Step 3 is replaced by:

- f1(s) = f0(s) sum_a g_a exp(a s + b_a), a mixture of tilts with a = 1, 1.5, ..., 4, fitted by EM (2000 steps) with a Dirichlet(2) prior on g and the same Beta(1, 9) prior on pi. LLR = log sum_a g_a exp(a s + b_a), still increasing in s, so the evidence alone still ranks as the bag score.

Nothing else changed.

### Amendment 2: after seeing the TD of seeds 0-9 (version 1, results in {setting}/dev-v1)
Version 1 failed in development: headline 14.6 / 66.4 / 73.7 TD % (sparse / medium / full) against 46.5 (ConvAE HT) / 69.0 / 76.0 (bags + HT), and `graph-only` made no discoveries.

Reason, visible without labels: the mean posterior is well below the fitted pi (`posterior_share` against `share`). theta = logit(pi) + LLR counts the prior twice, since with a coupling the null neighbours lower the log-odds further; unlabelled neighbours then pull towards null as strongly as known nulls, so the graph carries no information on where H1 is denser than H0.

Version 2 (one change, used everywhere, also in the rule and in graph-only):
- theta_i = h + LLR_i, with h set so that the posterior probabilities of the free nodes sum to pi n_H1.
- The J grid gains 16, as larger couplings are now usable. Default J = 4 and the rule are unchanged.

Version 2 is the headline of the confirmation whatever its development result; version 1 is confirmed as a secondary. No further changes.
