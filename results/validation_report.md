# Validation & Clustering Report

## NOAA Qualitative Validation
The following number of active regions were reported by NOAA (Note: SRS files report previous day's observations):
- 2024-10-05: 12 regions
- 2024-10-06: 10 regions
- 2024-10-07: 9 regions
- 2024-10-08: 10 regions
- 2024-10-09: 10 regions
- 2024-10-12: 8 regions
- 2024-10-13: 7 regions

*Note: Without exact WCS (World Coordinate System) metadata mapped to solar heliocentric coordinates, we cannot establish a direct 1-to-1 correlation between the NOAA regions and the detected pixels. Thus, NOAA summaries are used strictly for qualitative confirmation that active regions were present.*

## Unsupervised Clustering Strategy
Instead of manually designing pseudo-labels, we utilized **Principal Component Analysis (PCA)** and **K-Means Clustering** to discover natural morphological groups from the 15 extracted image features (e.g. Area, Max Intensity, Circularity).

We evaluated cluster numbers from K=2 through K=8 using Silhouette Score, Davies-Bouldin Index, and the Elbow Method. While K=2 achieved the highest raw Silhouette score, we selected **K=3** to maximize scientific interpretability, classifying active regions into three natural morphologies (e.g., Small, Medium, Large/Bright Plages).

## Cluster Distribution
The algorithm automatically partitioned the active regions into distinct clusters based on multivariate feature similarities. Check `cluster_analysis.csv` for detailed centroids.
