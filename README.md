# Spofe: Interpretable Feature Interaction for Tabular Data

This repository accompanies **“Interpretable Feature Interaction via Statistical Self-supervised Learning on Tabular Data”** by Xiaochen Zhang and Haoyi Xiong. The paper introduces **Spofe** (*Self-supervised Sparse Polynomial Feature Extraction*), a method for finding interpretable main effects and feature interactions in tabular data without using labels to learn the representation.

Spofe combines kernel principal component analysis (KPCA), sparse polynomial features, and a weighted multi-objective knockoff procedure. Its goal is to retain KPCA's ability to capture nonlinear structure while expressing that structure as a small set of terms in the original variables.

- Paper: [arXiv:2503.18048](https://arxiv.org/abs/2503.18048)
- Published version: [DOI: 10.1088/2632-2153/ae3104](https://doi.org/10.1088/2632-2153/ae3104)

## Method overview

Given a data matrix \(X \in \mathbb{R}^{n \times p}\), Spofe proceeds in four stages:

1. **Generate self-supervised signals.** Apply KPCA to the input data and retain the leading kernel principal components (kPCs) and their scaled eigenvalues. No target labels are needed for this representation step.
2. **Build a polynomial basis.** Expand the input variables into polynomial terms, including individual variables, powers, and interactions.
3. **Score terms with weighted knockoffs.** Compare original and knockoff polynomial features across the kPC objectives, weighting the objectives by the corresponding eigenvalues. This produces a statistic for each polynomial term.
4. **Estimate significance and select terms.** Estimate p-values from the statistics and select terms using a p-value threshold, a fixed number of terms, or validation-based selection. The paper uses fixed-length selection for prediction comparisons and percentile-based selection for interpretation analyses.

The selected terms are readable expressions such as \(x_i\), \(x_i^2\), and \(x_i x_j\), which can expose both individual effects and interactions.

## Experiments in the paper

The paper evaluates Spofe on six real-world datasets spanning classification and regression:

| Dataset | Task | Domain |
| --- | --- | --- |
| Higgs | Binary classification | High-energy physics |
| Yahoo | 5-class classification | Web search |
| Bias | Regression | Weather forecasting |
| Facial | Regression | Medical imaging |
| Song | Regression | Music analysis |
| Superconductivity | Regression | Materials science |

The reported setup repeats experiments at least 10 times, uses up to 15,000 randomly sampled training examples and at least 2,000 test examples, and evaluates cosine, RBF, sigmoid, and random Fourier feature kernels. Classification is measured by accuracy and regression by mean squared error. The paper compares selected features with KPCA, sparse KPCA, and additional supervised and unsupervised baselines. It reports using `knockpy` for knockoff implementation and scikit-learn for KPCA and baseline methods.

For the predictive comparisons, the paper evaluates fixed selection sizes of 10, 20, 50, 100, and 150 polynomial terms. The number of retained kPCs is set to 50 for reported results after an analysis found little impact from that parameter in the examined settings.

## Data and reproducibility

The paper uses publicly available datasets. Dataset access, preprocessing, and exact experimental details should follow the corresponding dataset sources and the paper. In particular, the reported experiments first apply a knockoff filter for variable selection before constructing polynomial features; the paper's dataset table reports the resulting variable counts.

See the paper and the implementation in this repository for the code-specific installation and run instructions.

## Citation

If you use Spofe, please cite the paper:

```bibtex
@article{zhang2026interpretable,
  title   = {Interpretable feature interaction via statistical self-supervised learning on tabular data},
  author  = {Zhang, Xiaochen and Xiong, Haoyi},
  journal = {Machine Learning: Science and Technology},
  volume  = {7},
  number  = {1},
  pages   = {015022},
  year    = {2026},
  doi     = {10.1088/2632-2153/ae3104}
}
```
