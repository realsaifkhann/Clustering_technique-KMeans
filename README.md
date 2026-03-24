# K-Means Clustering

An unsupervised machine learning algorithm that partitions data into K distinct, non-overlapping clusters based on feature similarity.

---


## Overview

K-Means is an **unsupervised learning** algorithm. Unlike supervised algorithms, it receives no labels — it discovers structure in the data on its own by grouping similar points together.

The algorithm requires the number of clusters K to be specified in advance.

---

## How It Works

K-Means follows a simple iterative process:

**Step 1 — Initialize:** Place K centroids in the feature space (randomly or using K-Means++).

**Step 2 — Assign:** Each data point is assigned to the nearest centroid using Euclidean distance.
```
distance(x, μ) = √[ Σ (xᵢ − μᵢ)² ]
```

**Step 3 — Update:** Each centroid is moved to the mean position of all points currently assigned to it.

**Step 4 — Repeat:** Steps 2 and 3 repeat until centroids no longer move — this is called **convergence**.

---

## K-Means++ Initialization

Standard K-Means uses random initialization, which risks placing multiple centroids in the same region and converging to a poor local minimum.

**K-Means++ solves this with distance-weighted seeding:**

1. Pick the first centroid C1 uniformly at random.
2. For every remaining point x, compute D(x) — its distance to the nearest already-chosen centroid.
3. Select the next centroid with probability proportional to D(x)².
4. Repeat until all K centroids are chosen.
5. Run standard K-Means from this initialization.

**The selection probability formula:**
```
P(x) = D(x)² / Σ D(x')²
```

Points far from existing centroids are more likely to be selected, ensuring the initial centroids are spread across the data.

| Property | Random Init | K-Means++ |
|---|---|---|
| Risk of bad local minimum | High | Low |
| Initialization speed | Faster | Slightly slower |
| Convergence speed | Slower | Faster |
| sklearn default | No | Yes |

> K-Means++ does not change the K-Means algorithm itself — only the initialization step.

---

## Selecting Optimal K

### Elbow Method

Runs K-Means for a range of K values and plots **WCSS (Within-Cluster Sum of Squares)** against K. The point where the curve bends sharply — the "elbow" — indicates the optimal K.

**WCSS formula:**
```
WCSS = Σₖ Σᵢ∈Cₖ ‖xᵢ − μₖ‖²

where μₖ = centroid of cluster k
```

- WCSS always decreases as K increases.
- The elbow is where adding more clusters gives diminishing returns.
- The elbow can sometimes be ambiguous — use alongside the Silhouette Score for confirmation.

### Silhouette Score

Measures how well-separated clusters are. Computed for every individual point, then averaged.

For each point P:
```
a(P) = mean distance from P to all other points in its own cluster
b(P) = mean distance from P to all points in the nearest other cluster

s(P) = ( b(P) − a(P) ) / max( a(P), b(P) )
```

**Overall Silhouette Score = mean of s(P) across all points.**

| Score Range | Interpretation |
|---|---|
| Close to +1 | Point is well inside its cluster, far from others |
| Close to 0 | Point lies on the boundary between two clusters |
| Close to −1 | Point is likely assigned to the wrong cluster |

A good clustering typically has a mean silhouette score above **0.5**.

Select the K that produces the **highest silhouette score**.

### Recommended Approach

Use both methods together:

1. Apply the **Elbow Method** to narrow down to 2–3 candidate values of K.
2. Apply the **Silhouette Score** to select the best K among those candidates.

---

## Evaluation Metrics

### Inertia (WCSS)

Measures compactness of clusters. Lower is better, but always decreases with K — use for relative comparison only.

### Silhouette Score

Measures both cohesion (how tight each cluster is) and separation (how distinct clusters are from each other). Higher is better. Range: −1 to +1.

### `kmeans.labels_`

After calling `.fit()`, sklearn stores the cluster assignment for every point in `kmeans.labels_`. This is equivalent to the output of `fit_predict()`.
```
fit_predict(X)  ≡  fit(X) followed by accessing labels_
```

---

## Key Concepts

**Centroid:** The mean position of all points in a cluster. It may not correspond to any actual data point.

**Convergence:** The algorithm is said to have converged when centroid positions no longer change between iterations — assignments have stabilized.

**Local minimum:** K-Means is not guaranteed to find the global optimum. It can converge to a suboptimal solution depending on initialization. This is why `n_init` (number of restarts) is important.

**Objective function:** K-Means minimizes WCSS (Inertia). Every iteration is guaranteed to reduce or maintain WCSS — it never increases.

**Time complexity:** O(n × K × iterations × features) — scales well to large datasets.

---

## Advantages and Limitations

| Advantages | Limitations |
|---|---|
| Simple and fast | Must specify K in advance |
| Scales to large datasets | Sensitive to outliers (uses mean) |
| Easy to interpret | Assumes spherical, equal-sized clusters |
| Guaranteed to converge | May converge to local minimum |
| Works well when clusters are compact | Struggles with irregular cluster shapes |

---

## Important Hyperparameters

| Hyperparameter | Description | Recommended |
|---|---|---|
| `n_clusters` | Number of clusters K | Use Elbow + Silhouette to decide |
| `init` | Initialization method | `'k-means++'` (default, preferred) |
| `n_init` | Number of times to run with different seeds | `10` (default) |
| `max_iter` | Maximum iterations per run | `300` (default) |
| `tol` | Convergence tolerance | `1e-4` (default) |
| `random_state` | Seed for reproducibility | Set a fixed integer for portfolio projects |

---

## Common Use Cases

- Customer segmentation based on purchasing behavior
- Document and topic clustering in NLP
- Image compression by reducing color palette
