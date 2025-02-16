# ML Lab 04: K-Means 

## Overview
This lab explores **K-Means** and provides the steps to apply K-Means algorithm on dataset. As a further enhancement, detailed explanation on K-Means algorithm is added to this lab material. In addition, another clustering algorithm which is  **DBSCAN** is added to provide comparison of performances for both K-Means and DBSCAN on a dataset containing customer segmentation data. The goal is to compare both techniques using **Silhouette Score** to determine the best clustering approach.



## Clustering Methods
### 1. K-Means Clustering
- Uses the **Elbow Method** to determine the optimal number of clusters.
- Groups data into `k` clusters by minimizing the within-cluster variance.
- Assumes clusters are spherical and equally sized.

### 2. DBSCAN Clustering
- A **density-based algorithm** that automatically finds clusters.
- Identifies **noise points (outliers)** as `-1`.
- Works well with clusters of varying densities and shapes.

## Evaluation Metrics
- **Silhouette Score**: Measures how well each point fits within its assigned cluster.
  - **Range:** `-1` (bad clustering) to `1` (good clustering).
  
## Results
- **K-Means Silhouette Score:** `0.5539`
- **DBSCAN Silhouette Score:** `0.6056`
- DBSCAN outperforms K-Means because:
  - It handles outliers better.
  - It detects non-spherical clusters.

## Conclusion
DBSCAN performed better than K-Means for this dataset. This suggests that density-based clustering may be more suitable for customer segmentation when clusters are not well-separated or when outliers exist.


