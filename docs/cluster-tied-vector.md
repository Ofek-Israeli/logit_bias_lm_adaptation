# Cluster-Tied Vector (beta[K])

The **cluster-tied vector** is one of three **deltas model classes** in the learning-bias workflow (alongside raw per-token vector and FFN (PCA + feedforward)). This document describes the cluster-tied parameterization, how to build the cluster map, and how it is used in learn-deltas and reinforce-deltas. For the full workflow context, see [repo_description.md](repo_description.md).

---

## 1. What It Is

- **Config**: `CLUSTER_TIED` in Kconfig (Deltas Model Class → Cluster-tied vector).
- **Idea**: A fixed mapping \(c\colon \{0,\ldots,V-1\} \to \{0,\ldots,K-1\}\) from token id to cluster id; learn a vector \(\beta \in \mathbb{R}^K\) and set \(\delta_a = \beta_{c(a)}\). So instead of \(V\) free parameters (raw delta), you have \(K \ll V\) parameters. Reduces parameters and can improve generalization.
- **Requirement**: A precomputed cluster map must be built once with `make build-clusters`; its path is set via `CLUSTER_MAP_PATH` in menuconfig.

Cluster-tied can be enabled in any combination with raw vector and FFN. In **reinforce-deltas**, when both raw and cluster-tied are enabled, the run trains **two** parameter sets from the same REINFORCE gradient: the cluster-tied \(\beta\) (updated via scatter-add over token indices into cluster indices) and a separate per-token raw vector \(\delta_{\mathrm{raw}}\) (updated with the full gradient). Both are validated and checkpointed alongside the FFN (if enabled).

---

## 2. Building the Cluster Map

**Script**: `learning_bias/delta/build_clusters.py` (invoked as **`make build-clusters`**).

To use the cluster-tied model class, a mapping from token id to cluster id must be built once:

1. **Generate answers** for a subset of problems (e.g. from the “cluster” split in the split YAML).
2. **Build a corpus** of unique whitespace-split strings from those answers; embed the corpus with a sentence-transformers model and run KMeans with \(K\) clusters to obtain \(K\) centroids; then embed each LLM tokenizer token (decode each vocab id to string) and assign it to the nearest centroid.
3. **Save** `token_to_cluster.npy` (length \(V\)) and optionally other artifacts (e.g. `kmeans_model.pkl`, `cluster_corpus.json`).

Output is written under `OUTPUT_DIR/clusters/clusters_<timestamp>/`. The path to `token_to_cluster.npy` is set in menuconfig under **Deltas Model Class → Clustering** (`CLUSTER_MAP_PATH`). This map is then used by both learn-deltas and reinforce-deltas when the cluster-tied model class is selected.

Train/valid/test (and optionally a “cluster” split for building clusters) are defined in the split YAML (e.g. `learning_bias/train_valid_test.yaml`). Use the “cluster” subset to choose which problems are used to build the cluster corpus.

---

## 3. Kconfig (Clustering Menu)

When `CLUSTER_TIED=y`, the **Clustering** submenu under Deltas Model Class is shown. Options include:

- **Cluster map path** (`CLUSTER_MAP_PATH`) — Path to `token_to_cluster.npy` produced by `make build-clusters`.
- **Embedding model** (`CLUSTER_EMBEDDING_MODEL`) — Sentence-transformers model used to embed strings and tokenizer tokens for KMeans.
- **Number of clusters K** (`CLUSTER_K`) — Each cluster gets one shared bias parameter.
- **Normalization** (`CLUSTER_NORMALIZE`) — L2-normalize embeddings before KMeans.
- **Batch sizes** — For answer generation and for embedding.
- **Max samples** (`CLUSTER_MAX_SAMPLES`) — Limit problems used for building clusters (0 = all).
- **Cluster output directory** (`CLUSTER_OUTPUT_DIR`) — Where `make build-clusters` writes artifacts; empty defaults to `<OUTPUT_DIR>/clusters`.

---

## 4. Use in Learn-Deltas and Reinforce-Deltas

### Learn-deltas

The per-token Monte Carlo estimates can be aggregated into cluster-level \(\beta\) and optionally expanded back to \(\delta_a = \beta_{c(a)}\) for validation/checkpointing. When `ENCODER_ENABLE=y`, a PCA+FFN is trained on the current deltas at each checkpoint; both raw/cluster and FFN-delta validation metrics are logged. With `DELTA_LOGZ_ENABLE=y`, up to 6 curves can appear (raw, cluster, FFN) \(\times\) (Q/tau, logZ).

### Reinforce-deltas

When the deltas model class is **cluster-tied**, the learned parameters are \(\beta \in \mathbb{R}^K\); \(\delta\) is recovered as \(\delta_a = \beta_{c(a)}\). Gradients from the REINFORCE estimator are summed into \(\beta\) (via scatter-add over token indices into cluster indices), and gradient ascent is applied in the reduced space. When **both** raw and cluster-tied are enabled, a separate per-token vector \(\delta_{\mathrm{raw}}\) is also updated with the full gradient each step, so that raw and cluster models are trained in parallel and validated separately (alongside the FFN if enabled).

Periodic checkpoints are named `checkpoint_evals_NNNNNNNN.pt` (and `_beta.pt`, `_raw.pt`, `_ffn.pt` when applicable). When `VAL_SAVE_BEST=y`, the best checkpoint by validation correctness is saved as `checkpoint_best.pt`, plus `checkpoint_best_beta.pt` and `checkpoint_best_raw.pt` when cluster-tied and raw are enabled.

---

## 5. Checkpoint Evaluation and Test

Checkpoint evaluation (`make eval-cp`) and test (`make test`) discover and load checkpoints (delta, or **beta + cluster map**, or raw), build a logits processor from the loaded bias (expanding \(\beta\) to \(\delta\) when cluster-tied via the same cluster map), and evaluate on the configured subset. The cluster map path must remain valid so that cluster-tied checkpoints can be applied at inference.
