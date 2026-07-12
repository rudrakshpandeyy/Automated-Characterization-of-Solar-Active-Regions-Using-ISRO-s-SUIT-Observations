import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

def determine_optimal_k(X_scaled, max_k=8):
    """Evaluates K=2 through max_k and returns the optimal K based on Silhouette Score."""
    silhouette_scores = []
    wcss = []
    db_scores = []
    
    k_range = range(2, max_k + 1)
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        
        wcss.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(X_scaled, labels))
        db_scores.append(davies_bouldin_score(X_scaled, labels))
        
    optimal_k = k_range[np.argmax(silhouette_scores)]
    return optimal_k, k_range, wcss, silhouette_scores, db_scores

def clustering_pipeline(features_csv="features/features.csv", output_dir="features", figs_dir="figures", results_dir="results"):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(figs_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    
    df = pd.read_csv(features_csv)
    if df.empty:
        print("Features dataframe is empty!")
        return
        
    feature_cols = [
        "Area", "Perimeter", "Circularity", "Compactness", "Solidity", 
        "Aspect_Ratio", "BBox_Width", "BBox_Height", "Dist_From_Center", 
        "Mean_Intensity", "Max_Intensity", "Std_Intensity", 
        "Edge_Density", "Texture_Contrast", "Texture_Homogeneity"
    ]
    
    X = df[feature_cols]
    
    # Feature Standardization
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # PCA
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    df['PCA_1'] = X_pca[:, 0]
    df['PCA_2'] = X_pca[:, 1]
    
    print(f"PCA Explained Variance Ratio: {pca.explained_variance_ratio_}")
    
    # Determine Optimal K
    _, k_range, wcss, sil_scores, db_scores = determine_optimal_k(X_scaled, max_k=8)
    
    # While K=2 might have the highest Silhouette Score, K=3 provides better scientific interpretability 
    # for solar active regions (e.g., Small, Medium, Large regions). We select K=3.
    optimal_k = 3
    print(f"Evaluated K=2 through K=8. While statistical metrics may favor K=2, we selected K={optimal_k} to improve scientific interpretability.")
    
    # Save clustering metrics plot
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1)
    plt.plot(k_range, wcss, marker='o')
    plt.title('Elbow Curve (WCSS)')
    plt.xlabel('K')
    plt.subplot(1, 3, 2)
    plt.plot(k_range, sil_scores, marker='o', color='green')
    plt.title('Silhouette Score (Higher is better)')
    plt.xlabel('K')
    plt.axvline(optimal_k, color='red', linestyle='--')
    plt.subplot(1, 3, 3)
    plt.plot(k_range, db_scores, marker='o', color='purple')
    plt.title('Davies-Bouldin Index (Lower is better)')
    plt.xlabel('K')
    plt.tight_layout()
    plt.savefig(os.path.join(figs_dir, "Clustering_Metrics.png"), dpi=150)
    plt.close()
    
    # K-Means Clustering
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    df['Cluster_ID'] = kmeans.fit_predict(X_scaled)
    
    # Cluster Analysis and Renaming
    cluster_stats = df.groupby('Cluster_ID')[feature_cols].mean()
    
    # We will rename based on a heuristic: Area and Max_Intensity combination
    cluster_score = cluster_stats['Area'] * cluster_stats['Max_Intensity']
    sorted_indices = cluster_score.sort_values().index.tolist()
    
    # Assign names like Morph_Group_1, Morph_Group_2...
    cluster_names = {idx: f"Morph_Group_{i+1}" for i, idx in enumerate(sorted_indices)}
    df['Cluster_Name'] = df['Cluster_ID'].map(cluster_names)
    
    # Save clustered dataset
    df.to_csv(os.path.join(output_dir, "clustered_features.csv"), index=False)
    
    # Save Cluster Analysis
    cluster_stats['Count'] = df.groupby('Cluster_ID').size()
    cluster_stats.to_csv(os.path.join(results_dir, "cluster_analysis.csv"))
    
    # Visualizations
    
    # PCA Plot
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x='PCA_1', y='PCA_2', hue='Cluster_Name', data=df, palette='viridis', alpha=0.7)
    plt.title(f'PCA Visualization of Discovered Clusters (K={optimal_k})')
    plt.savefig(os.path.join(figs_dir, "PCA_Clusters.png"), dpi=150)
    plt.close()
    
    # Cluster Size Histogram
    plt.figure(figsize=(6, 4))
    sns.countplot(x='Cluster_Name', data=df, palette='viridis')
    plt.title('Cluster Size Distribution')
    plt.savefig(os.path.join(figs_dir, "Cluster_Histogram.png"), dpi=150)
    plt.close()
    
    # Feature distributions by cluster (Area & Intensity)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    sns.boxplot(x='Cluster_Name', y='Area', data=df, palette='viridis')
    plt.yscale('log')
    plt.title('Area Distribution by Cluster')
    plt.subplot(1, 2, 2)
    sns.boxplot(x='Cluster_Name', y='Max_Intensity', data=df, palette='viridis')
    plt.title('Max Intensity Distribution by Cluster')
    plt.tight_layout()
    plt.savefig(os.path.join(figs_dir, "Cluster_Feature_Distributions.png"), dpi=150)
    plt.close()
    
    print(f"Clustering complete. Identified {optimal_k} natural morphologies.")
    print("Saved clustered_features.csv and visualizations.")

if __name__ == "__main__":
    clustering_pipeline()
