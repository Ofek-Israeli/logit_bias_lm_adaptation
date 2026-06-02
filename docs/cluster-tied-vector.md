# Cluster-Tied Vector (beta[K])

The **cluster-tied vector** parameterization maps each vocabulary token to a cluster id and learns one bias value per cluster. In the current closed-form pipeline, clusters are built with **`make build-clusters`**, optional post-processing uses **`make transform-bias-by-cluster-visits`**, and checkpoints are evaluated with **`make evaluate`**.

For the full workflow context, see [repo_description.md](repo_description.md) and [learning_bias/README.md](../learning_bias/README.md).

---

## 1. What It Is

- **Idea**: A fixed mapping \(c\colon \{0,\ldots,V-1\} \to \{0,\ldots,K-1\}\) from token id to cluster id; learn or aggregate cluster-level statistics and set \(\delta_a = \beta_{c(a)}\). Instead of treating every token independently, you share parameters across \(K \ll V\) clusters.
- **Requirement**: A precomputed cluster map must be built once with `make build-clusters`; its path is set via `CLUSTER_MAP_PATH` in the build-clusters Kconfig menu.

---

## 2. Building the Cluster Map

**Script**: `learning_bias/delta/build_clusters.py` (invoked as **`make build-clusters`**).

1. **Generate answers** for a subset of problems (e.g. from the “cluster” split in the split YAML).
2. **Build a corpus** of unique whitespace-split strings from those answers; embed the corpus with a sentence-transformers model and run KMeans with \(K\) clusters to obtain \(K\) centroids; then embed each LLM tokenizer token (decode each vocab id to string) and assign it to the nearest centroid.
3. **Save** `token_to_cluster.npy` (length \(V\)) and optionally other artifacts (e.g. `kmeans_model.pkl`, `cluster_corpus.json`).

Output is written under the configured cluster output directory (defaults to `<OUTPUT_DIR>/clusters/`). Use the “cluster” subset in the split YAML to choose which problems feed the cluster corpus.

---

## 3. Kconfig (build-clusters menu)

Options include:

- **Cluster map path** (`CLUSTER_MAP_PATH`) — Path to `token_to_cluster.npy` produced by `make build-clusters`.
- **Embedding model** (`CLUSTER_EMBEDDING_MODEL`) — Sentence-transformers model used to embed strings and tokenizer tokens for KMeans.
- **Number of clusters K** (`CLUSTER_K`) — Number of clusters.
- **Normalization** (`CLUSTER_NORMALIZE`) — L2-normalize embeddings before KMeans.
- **Batch sizes** — For answer generation and for embedding.
- **Max samples** (`CLUSTER_MAX_SAMPLES`) — Limit problems used for building clusters (0 = all).
- **Cluster output directory** (`CLUSTER_OUTPUT_DIR`) — Where `make build-clusters` writes artifacts.

---

## 4. Using Clusters in the Closed-Form Pipeline

After building a bias vector (e.g. via `log-bias` or `laplacian-smoothed-log-bias`), **`make transform-bias-by-cluster-visits`** aggregates token-level bias using token visit counts from `ips_matrix` and the token-to-cluster map. The resulting `.pt` output is accepted directly by **`make evaluate`**.

Typical flow:

```bash
make build-clusters LB_CONFIG_FILE=configs/targets/build_clusters.cfg
make ips_matrix LB_CONFIG_FILE=configs/targets/math_ips_matrix.cfg
make log-bias LB_CONFIG_FILE=configs/targets/log_bias.cfg
make transform-bias-by-cluster-visits LB_CONFIG_FILE=configs/targets/transform_bias_by_cluster_visits.cfg
make evaluate LB_CONFIG_FILE=configs/targets/evaluate.cfg
```

---

## 5. Checkpoint Evaluation

**`make evaluate`** and **`make test`** load supported checkpoint formats (including cluster-transformed bias vectors) and apply them at inference via a logits processor. The cluster map path must remain valid when evaluating cluster-derived checkpoints.
