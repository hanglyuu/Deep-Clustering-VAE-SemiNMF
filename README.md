# Deep clustering with a VAE and Semi-NMF

A variational autoencoder (VAE) can reconstruct a handwritten digit even when its embedding lies closer to digits of another class. This project asks what happens when the encoder must also produce embeddings that a small set of cluster centers can explain. It trains the VAE and the clustering model end to end. On MNIST, the fully connected joint model reached **83.26% clustering accuracy**, compared with **73.89%** for k-means on frozen VAE embeddings. [Thesis, Table 1](./MasterThesis_HangLyu.pdf#page=34)

This repository accompanies Hang Lyu’s MSc thesis at Eindhoven University of Technology, *Deep Clustering via Joint Variational Autoencoder and Non-negative Matrix Factorization with Proximal Gradient Optimization*. [University thesis record](https://research.tue.nl/en/studentTheses/deep-clustering-via-joint-variational-autoencoder-and-non-negativ/)

## How the model works

Each input has two paths through the model. The decoder takes a random sample from the encoder’s posterior distribution and reconstructs the input. The clustering branch uses the posterior mean, giving each sample a deterministic target for matrix factorization.

```mermaid
flowchart TD
    X["Input x"] --> E["VAE encoder"]
    E --> Q["Posterior mean μ and log variance"]
    Q -->|"Sample z"| D["VAE decoder"]
    D --> R["Reconstructed input"]
    Q -->|"Use mean μ"| F["Factorization error"]
    Y["Sample assignment row y"] --> P["Weighted sum yC"]
    C["Latent cluster centers C"] --> P
    P --> F
    Y --> H["Cluster ID via argmax"]
    F -.->|"Gradient updates encoder"| E
```

Stack the posterior means into a real-valued matrix *M* of shape `N × d`, where *N* is the number of samples and *d* is the latent dimension. Semi-NMF fits `M ≈ Y @ C` using *K* cluster centers. The assignment matrix *Y* has shape `N × K`. Each row gives one sample’s cluster weights, all in `[0, 1]`. The center matrix *C* has shape `K × d`, and its coordinates can be positive or negative. For MNIST with `K = d = 10`, a digit has ten latent coordinates and ten membership weights. If its assignment row is one-hot, the weighted sum selects exactly one center and the factorization error becomes the squared distance to that center.

## From pretraining to cluster labels

1. **Pretrain the VAE.** Learn an initial representation using reconstruction loss and a KL penalty. Image experiments use binary cross-entropy on pixels scaled to `[0, 1]`. The fully connected Reuters experiment uses mean squared error on TF-IDF features.
2. **Initialize the factors.** Encode the dataset, seed *C* with k-means++ on the posterior means, and start *Y* with random weights. Each sample keeps its own assignment row across minibatches.
3. **Alternate two updates per minibatch.** With *Y* fixed, one Adam optimizer updates *C* and the VAE. Run the encoder and decoder again with the updated weights. With *C* fixed, a second Adam optimizer updates the batch’s rows of *Y* and the VAE. The smooth loss for minibatch *B* is

   `loss(B) = reconstruction(B) + β × KL(B) + λ × MSE(M[B], Y[B] @ C)`

   Here `M[B]` and `Y[B]` select the rows for the current minibatch, and `@` denotes matrix multiplication. The KL weight warms up from pretraining onward. The factorization weight ramps up once joint training starts. Its gradient moves the encoder’s embeddings as well as the factors.
4. **Sharpen the assignments.** After the second Adam step, the default update clips the batch’s weights to `[0, 1]` and applies Exclusive Lasso shrinkage to discourage several large weights in the same row. Adaptive PRIMP (`binary_mode='improved'`) takes the midpoint *t* of each row’s two largest entries and updates each entry *v* in that row.

   *v* ← clip(*v* + κ(*v* − *t*), 0, 1).

   For a row starting this step at `[0.50, 0.35, 0.15]`, the threshold is 0.425. Only the first entry moves up. Rows can remain soft and their weights need not sum to one.
5. **Evaluate the partition.** Each sample’s largest weight gives its predicted cluster. Class labels enter only when scoring. Hungarian matching aligns arbitrary cluster IDs with class IDs for accuracy (ACC) and weighted F1. The notebooks also report normalized mutual information (NMI), adjusted Rand index (ARI), and purity. With `split='all'`, MNIST training and test images form a single clustering pool.

## Run the MNIST example

From the repository root, install the dependencies and open the main notebook. Run its cells from top to bottom.

```bash
python -m pip install -r requirements.txt
jupyter lab mnist.ipynb
```

The default run samples **2,000 images**, uses a fully connected VAE with **10 latent dimensions**, and trains for **5 pretraining + 20 joint epochs**. MNIST downloads on first use. Set `architecture='conv'` to try the convolutional VAE or `n_samples=None` to use the whole pool. The experiment notebooks import their common code with `%run ./functions.ipynb` and can be run independently from this directory.

The notebook displays training curves, evaluation scores and a heatmap of *Y*. Set `save_results=True` to export the embeddings, assignments and centers in `results/mnist/embedding.npz`, alongside `history.csv` and `metrics.csv`.

## Results reported in the thesis

The table gives clustering accuracy (%) from the original experiments. The notebooks use shorter default runs, and the repository preserves only part of the original training configuration. [Tables 1, 2 and 4](./MasterThesis_HangLyu.pdf)

| Method | MNIST | Fashion-MNIST | Reuters-10K |
|---|---:|---:|---:|
| k-means on input features | 52.29 | 51.07 | 69.86 |
| Frozen VAE → k-means | 73.89 | 60.55 | 74.36 |
| Frozen VAE → NMF | 66.74 | 58.26 | 74.01 |
| Joint VAE–Semi-NMF, fully connected | 83.26 | 63.75 | **75.08** |
| Joint VAE–Semi-NMF, convolutional | **85.68** | **65.04** | 43.01 |

Convolution improved ACC on both image datasets. On Reuters-10K, the fully connected model worked better on the 2,000 TF-IDF features. The public notebook offers two ways to rebuild the four-topic corpus. Its optional convolutional variant pads the feature vector into a square, where neighboring cells depend on vocabulary order. The original document IDs, vocabulary and convolutional layout were not preserved.

## Repository files

| File | What to use it for |
|---|---|
| [mnist.ipynb](./mnist.ipynb) | Start here for the main experiment. Train either VAE architecture, inspect assignment weights, export results or resume from a checkpoint. |
| [functions.ipynb](./functions.ipynb) | Read the shared implementation of data loading, AE/VAE models, factorization, assignment updates, the two-optimizer training loop and evaluation metrics. |
| [baselines.ipynb](./baselines.ipynb) | Compare raw-feature k-means, Gaussian mixtures and NMF with clustering on frozen AE/VAE embeddings. Examine how factor initialization affects fixed-feature clustering. |
| [deep_clustering.ipynb](./deep_clustering.ipynb) | Run neural clustering comparisons, including DEC, IDEC, DCN, VaDE, ADMM-based clustering, CNN pseudo-labeling and joint AE/VAE + k-means. |
| [spectralnet.ipynb](./spectralnet.ipynb) | Compare spectral embeddings built with Euclidean affinities and affinities learned by a Siamese network. |
| [synthetic.ipynb](./synthetic.ipynb) | Inspect six 2D datasets, including moons, circles and blobs. Compare the original points, AE/VAE embeddings and jointly trained embeddings visually. |
| [matrix_factorization.ipynb](./matrix_factorization.ipynb) | Study the factor updates in isolation, from masked low-rank factorization and alternating least squares to NMF, Semi-NMF, symmetric NMF and early binary updates. |
| [analysis.ipynb](./analysis.ipynb) | Inspect t-SNE plots, confusion matrices and reconstructions. Enable individual experiments to compare loss terms, cluster counts, architectures and assignment regularizers. |
| [reuters_fashion.ipynb](./reuters_fashion.ipynb) | Run Fashion-MNIST or prepare Reuters-10K from RCV1. For Reuters, choose `raw_tokens` or `sklearn_variant` to build `data/reuters10k.npz`, then add `reuters10k` to `dataset_names`. |
| [MasterThesis_HangLyu.pdf](./MasterThesis_HangLyu.pdf) | Read the model objective and training algorithm in Chapter 4, dataset and evaluation definitions in Chapter 5, and results in Chapter 6 and Appendix C. |
| [requirements.txt](./requirements.txt) | Install the PyTorch, scientific Python and JupyterLab dependencies used by the notebooks. |
| [README.md](./README.md) | Project overview, run instructions, benchmark summary and file guide. |
