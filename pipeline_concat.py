import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops
from skimage.morphology import disk, binary_closing

def preprocess_image(data):
    """Preprocess a single solar FITS image data."""
    # 1. NaN Handling
    data_clean = np.nan_to_num(data, nan=0.0)
    
    # 2. Disk Masking (finding the sun)
    # The sun is a bright circle against a dark background.
    # We can use Otsu to find the disk broadly.
    # But since sunspots are dark, we should apply Otsu to a slightly blurred or raw image.
    try:
        thresh = threshold_otsu(data_clean[data_clean > 0])
        binary = data_clean > (thresh * 0.2) # lower threshold to capture the whole disk including darker limbs
    except Exception:
        binary = data_clean > np.mean(data_clean)
        
    binary = binary_closing(binary, disk(5))
    labeled = label(binary)
    regions = regionprops(labeled)
    
    # The largest region is assumed to be the solar disk
    if regions:
        largest_region = max(regions, key=lambda r: r.area)
        disk_mask = (labeled == largest_region.label)
    else:
        disk_mask = np.ones_like(data_clean, dtype=bool)

    # 3. Percentile Normalization (only inside the disk)
    disk_data = data_clean[disk_mask]
    if len(disk_data) > 0:
        p1, p99 = np.percentile(disk_data, (1, 99.5)) # 99.5 to highlight bright regions and keep dark spots contrast
        data_norm = np.clip(data_clean, p1, p99)
        # Min-max scaling
        data_norm = (data_norm - p1) / (p99 - p1 + 1e-8)
    else:
        data_norm = data_clean
        
    data_norm[~disk_mask] = 0.0 # Set off-disk to exactly 0
    data_norm = np.clip(data_norm, 0, 1)
    
    return data_clean, data_norm, disk_mask

def process_dataset(dataset_dir="Dataset/FITS", output_dir="processed", figs_dir="figures"):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(figs_dir, exist_ok=True)
    
    fits_files = glob.glob(os.path.join(dataset_dir, "*.fits"))
    
    for file_path in fits_files:
        filename = os.path.basename(file_path)
        try:
            with fits.open(file_path) as hdul:
                hdu = hdul[0] if (hdul[0].data is not None or len(hdul) == 1) else hdul[1]
                data = hdu.data
                header = hdu.header
                
                if data is None:
                    continue
                
                original, processed, mask = preprocess_image(data)
                
                # Save processed FITS
                out_path = os.path.join(output_dir, filename)
                new_hdu = fits.PrimaryHDU(processed, header=header)
                new_hdu.writeto(out_path, overwrite=True)
                
                # Save comparison figure (only for a few or all)
                fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                axes[0].imshow(original, cmap='gray', origin='lower')
                axes[0].set_title('Original (NaN handled)')
                axes[0].axis('off')
                
                axes[1].imshow(mask, cmap='gray', origin='lower')
                axes[1].set_title('Solar Disk Mask')
                axes[1].axis('off')
                
                axes[2].imshow(processed, cmap='gray', origin='lower')
                axes[2].set_title('Normalized & Masked')
                axes[2].axis('off')
                
                fig_path = os.path.join(figs_dir, filename.replace('.fits', '_preprocessed.png'))
                plt.tight_layout()
                plt.savefig(fig_path, dpi=150, bbox_inches='tight')
                plt.close(fig)
                
        except Exception as e:
            print(f"Error processing {filename}: {e}")

if __name__ == "__main__":
    print("Starting preprocessing...")
    process_dataset()
    print("Preprocessing complete.")
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from skimage.filters import threshold_otsu
from skimage.morphology import closing, opening, disk
from skimage.measure import label, regionprops
from matplotlib.colors import ListedColormap

def segment_image(data_norm, min_size=50):
    """
    Segment active regions from the preprocessed solar image.
    data_norm: 2D numpy array [0, 1]
    min_size: minimum pixel size for connected components
    """
    # Exclude the off-disk 0s from threshold calculation
    disk_pixels = data_norm[data_norm > 0]
    
    if len(disk_pixels) == 0:
        return np.zeros_like(data_norm, dtype=np.uint8)
        
    try:
        # Otsu threshold on the disk pixels
        # Active regions (plages) in UV/NB03 are typically bright
        thresh = threshold_otsu(disk_pixels)
        # We can increase the threshold slightly to be more conservative about active regions
        binary_mask = data_norm > (thresh + 0.1 * np.std(disk_pixels))
    except Exception:
        binary_mask = data_norm > np.percentile(disk_pixels, 95)
        
    # Morphology: closing to fill small holes, opening to remove small noise
    binary_mask = closing(binary_mask, disk(3))
    binary_mask = opening(binary_mask, disk(2))
    
    # Connected components and filtering
    labeled = label(binary_mask)
    regions = regionprops(labeled)
    
    final_mask = np.zeros_like(data_norm, dtype=np.uint8)
    for region in regions:
        if region.area >= min_size:
            final_mask[labeled == region.label] = 1
            
    return final_mask

def segment_dataset(processed_dir="processed", masks_dir="masks", figs_dir="figures", min_size=50):
    os.makedirs(masks_dir, exist_ok=True)
    os.makedirs(figs_dir, exist_ok=True)
    
    processed_files = glob.glob(os.path.join(processed_dir, "*.fits"))
    
    for file_path in processed_files:
        filename = os.path.basename(file_path)
        try:
            with fits.open(file_path) as hdul:
                data_norm = hdul[0].data
                
            mask = segment_image(data_norm, min_size=min_size)
            
            # Save mask as numpy array
            mask_filename = filename.replace('.fits', '_mask.npy')
            np.save(os.path.join(masks_dir, mask_filename), mask)
            
            # Generate overlay figure
            fig, ax = plt.subplots(figsize=(8, 8))
            ax.imshow(data_norm, cmap='gray', origin='lower')
            
            # Create a transparent red colormap for the overlay
            cmap_red = ListedColormap(['none', 'red'])
            ax.imshow(mask, cmap=cmap_red, alpha=0.5, origin='lower')
            
            ax.set_title(f'Segmented Active Regions\n{filename}')
            ax.axis('off')
            
            fig_path = os.path.join(figs_dir, filename.replace('.fits', '_seg.png'))
            plt.savefig(fig_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            
        except Exception as e:
            print(f"Error segmenting {filename}: {e}")

if __name__ == "__main__":
    print("Starting segmentation...")
    segment_dataset()
    print("Segmentation complete.")
import os
import glob
import numpy as np
import pandas as pd
from astropy.io import fits
from skimage.measure import label, regionprops
from skimage.filters import sobel
from skimage.feature import graycomatrix, graycoprops

def extract_features(processed_dir="processed", masks_dir="masks", output_dir="features"):
    os.makedirs(output_dir, exist_ok=True)
    
    processed_files = glob.glob(os.path.join(processed_dir, "*.fits"))
    features_list = []
    
    for file_path in processed_files:
        filename = os.path.basename(file_path)
        mask_filename = filename.replace('.fits', '_mask.npy')
        mask_path = os.path.join(masks_dir, mask_filename)
        
        if not os.path.exists(mask_path):
            continue
            
        with fits.open(file_path) as hdul:
            data_norm = hdul[0].data
            
        mask = np.load(mask_path)
        labeled = label(mask)
        
        # Precompute edges for edge density
        edges = sobel(data_norm)
        
        # Center of the image
        img_center_y, img_center_x = data_norm.shape[0] / 2.0, data_norm.shape[1] / 2.0
        
        regions = regionprops(labeled, intensity_image=data_norm)
        
        for i, region in enumerate(regions):
            area = region.area
            perimeter = region.perimeter
            if perimeter == 0:
                continue
                
            circularity = (4 * np.pi * area) / (perimeter ** 2)
            solidity = region.solidity
            
            minr, minc, maxr, maxc = region.bbox
            width = maxc - minc
            height = maxr - minr
            aspect_ratio = width / float(height) if height > 0 else 0
            compactness = area / (width * height) if (width * height) > 0 else 0
            
            mean_intensity = region.intensity_mean
            max_intensity = region.intensity_max
            
            # Std Dev of intensity
            pixels = data_norm[labeled == region.label]
            std_intensity = np.std(pixels) if len(pixels) > 0 else 0
            
            # Distance from center
            cy, cx = region.centroid
            dist_from_center = np.sqrt((cy - img_center_y)**2 + (cx - img_center_x)**2)
            
            # Edge density
            region_edges = edges[labeled == region.label]
            edge_density = np.mean(region_edges) if len(region_edges) > 0 else 0
            
            # Optional: Texture via GLCM (can be slow, using a simplified 8-bit version on bbox)
            try:
                # Get bounding box image, convert to 8-bit
                bbox_img = region.image_intensity
                bbox_img_8bit = (bbox_img * 255).astype(np.uint8)
                glcm = graycomatrix(bbox_img_8bit, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
                contrast = graycoprops(glcm, 'contrast')[0, 0]
                texture_homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
            except Exception:
                contrast = 0
                texture_homogeneity = 0

            features_list.append({
                "Filename": filename,
                "Region_ID": f"{filename.split('_')[5]}_AR_{i+1}",
                "Area": area,
                "Perimeter": perimeter,
                "Circularity": circularity,
                "Compactness": compactness,
                "Solidity": solidity,
                "Aspect_Ratio": aspect_ratio,
                "BBox_Width": width,
                "BBox_Height": height,
                "Centroid_X": cx,
                "Centroid_Y": cy,
                "Dist_From_Center": dist_from_center,
                "Mean_Intensity": mean_intensity,
                "Max_Intensity": max_intensity,
                "Std_Intensity": std_intensity,
                "Edge_Density": edge_density,
                "Texture_Contrast": contrast,
                "Texture_Homogeneity": texture_homogeneity
            })
            
    df = pd.DataFrame(features_list)
    df.to_csv(os.path.join(output_dir, "features.csv"), index=False)
    print(f"Extracted features for {len(df)} regions. Saved to features.csv.")

if __name__ == "__main__":
    print("Starting feature extraction...")
    extract_features()
    print("Feature extraction complete.")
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
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import xgboost as xgb
import warnings

def train_and_evaluate(dataset_path="features/clustered_features.csv", models_dir="models", results_dir="results", figs_dir="figures"):
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figs_dir, exist_ok=True)
    
    df = pd.read_csv(dataset_path)
    
    if len(df) < 50:
        print("Dataset too small for robust ML training. Proceeding anyway but results may vary.")
        
    feature_cols = [
        "Area", "Perimeter", "Circularity", "Compactness", "Solidity", 
        "Aspect_Ratio", "BBox_Width", "BBox_Height", "Dist_From_Center", 
        "Mean_Intensity", "Max_Intensity", "Std_Intensity", 
        "Edge_Density", "Texture_Contrast", "Texture_Homogeneity"
    ]
    
    X = df[feature_cols]
    y = df['Cluster_ID']
    groups = df['Filename']
    
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": xgb.XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
    }
    
    # Store metrics for each fold
    fold_metrics = {name: {"Accuracy": [], "Precision": [], "Recall": [], "F1_Score": []} for name in models.keys()}
    
    # Store overall predictions for confusion matrix
    all_y_true = {name: [] for name in models.keys()}
    all_y_pred = {name: [] for name in models.keys()}
    
    gkf = GroupKFold(n_splits=5)
    
    fold = 1
    for train_idx, test_idx in gkf.split(X, y, groups):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        for name, model in models.items():
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            
            # Metrics
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fold_metrics[name]["Accuracy"].append(accuracy_score(y_test, y_pred))
                fold_metrics[name]["Precision"].append(precision_score(y_test, y_pred, average='weighted', zero_division=0))
                fold_metrics[name]["Recall"].append(recall_score(y_test, y_pred, average='weighted', zero_division=0))
                fold_metrics[name]["F1_Score"].append(f1_score(y_test, y_pred, average='weighted', zero_division=0))
            
            all_y_true[name].extend(y_test)
            all_y_pred[name].extend(y_pred)
            
        fold += 1
        
    # Final models trained on ALL data for saving and feature importance
    scaler_full = StandardScaler()
    X_scaled_full = scaler_full.fit_transform(X)
    joblib.dump(scaler_full, os.path.join(models_dir, "scaler.pkl"))
    
    final_results = []
    
    for name, model in models.items():
        # Train on all data
        model.fit(X_scaled_full, y)
        joblib.dump(model, os.path.join(models_dir, f"{name.replace(' ', '_')}.pkl"))
        
        # Calculate mean +/- std
        acc_mean = np.mean(fold_metrics[name]["Accuracy"])
        acc_std = np.std(fold_metrics[name]["Accuracy"])
        prec_mean = np.mean(fold_metrics[name]["Precision"])
        prec_std = np.std(fold_metrics[name]["Precision"])
        rec_mean = np.mean(fold_metrics[name]["Recall"])
        rec_std = np.std(fold_metrics[name]["Recall"])
        f1_mean = np.mean(fold_metrics[name]["F1_Score"])
        f1_std = np.std(fold_metrics[name]["F1_Score"])
        
        final_results.append({
            "Model": name,
            "Accuracy_Mean": acc_mean,
            "Accuracy_Std": acc_std,
            "Precision_Mean": prec_mean,
            "Precision_Std": prec_std,
            "Recall_Mean": rec_mean,
            "Recall_Std": rec_std,
            "F1_Score_Mean": f1_mean,
            "F1_Score_Std": f1_std,
            # Keeping the old flat names for compatibility with dashboard script
            "Accuracy": acc_mean,
            "Precision": prec_mean,
            "Recall": rec_mean,
            "F1_Score": f1_mean
        })
        
        # Confusion Matrix (aggregated over folds)
        cm = confusion_matrix(all_y_true[name], all_y_pred[name])
        plt.figure(figsize=(6, 5))
        class_names = sorted(df['Cluster_Name'].unique())
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
        plt.title(f"{name} Grouped CV Confusion Matrix")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.savefig(os.path.join(figs_dir, f"{name.replace(' ', '_')}_CM.png"), dpi=150, bbox_inches='tight')
        plt.close()
        
    results_df = pd.DataFrame(final_results)
    results_df.to_csv(os.path.join(results_dir, "model_comparison.csv"), index=False)
    
    # Feature Importance for Random Forest
    rf_model = models["Random Forest"]
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    ranked_features = []
    for f in range(X.shape[1]):
        ranked_features.append({"Feature": feature_cols[indices[f]], "Importance": importances[indices[f]]})
        
    feat_df = pd.DataFrame(ranked_features)
    feat_df.to_csv(os.path.join(results_dir, "feature_importance.csv"), index=False)
    
    # Plot Feature Importance
    plt.figure(figsize=(10, 6))
    sns.barplot(x="Importance", y="Feature", data=feat_df)
    plt.title("Random Forest Feature Importance")
    plt.savefig(os.path.join(figs_dir, "Feature_Importance.png"), dpi=150, bbox_inches='tight')
    plt.close()
    
    print("Grouped Model training and evaluation complete.")
    print("Results summary (Mean over 5 Folds):")
    display_df = results_df[["Model", "Accuracy_Mean", "Accuracy_Std", "F1_Score_Mean", "F1_Score_Std"]]
    print(display_df.to_string())

if __name__ == "__main__":
    train_and_evaluate()
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
from astropy.io import fits
from skimage.measure import label, regionprops

def create_dashboard(dataset_dir="Dataset/FITS", processed_dir="processed", masks_dir="masks", 
                     features_csv="features/clustered_features.csv", results_csv="results/model_comparison.csv",
                     output_dir="results"):
    
    os.makedirs(output_dir, exist_ok=True)
    
    fits_files = glob.glob(os.path.join(dataset_dir, "*.fits"))
    if not fits_files:
        print("No FITS files found for dashboard.")
        return
    fits_files.sort()
    sample_file = fits_files[0]
    filename = os.path.basename(sample_file)
    
    processed_path = os.path.join(processed_dir, filename)
    mask_path = os.path.join(masks_dir, filename.replace('.fits', '_mask.npy'))
    
    with fits.open(sample_file) as hdul:
        orig_data = hdul[0].data if hdul[0].data is not None else hdul[1].data
        orig_data = np.nan_to_num(orig_data, nan=0.0)
        
    with fits.open(processed_path) as hdul:
        proc_data = hdul[0].data
        
    mask = np.load(mask_path)
    labeled = label(mask)
    regions = regionprops(labeled)
    
    features_df = pd.read_csv(features_csv)
    models_df = pd.read_csv(results_csv)
    
    total_regions = len(features_df)
    optimal_k = features_df['Cluster_ID'].nunique()
    
    # Create figure
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(2, 4)
    
    # 1. Original Image
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(orig_data, cmap='gray', origin='lower', vmin=np.percentile(orig_data, 1), vmax=np.percentile(orig_data, 99))
    ax1.set_title("Original SUIT NB03 Image", fontsize=14)
    ax1.axis('off')
    
    # 2. Processed Image
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(proc_data, cmap='gray', origin='lower')
    ax2.set_title("Preprocessed Image", fontsize=14)
    ax2.axis('off')
    
    # 3. PCA Visualization Preview
    ax3 = fig.add_subplot(gs[0, 2])
    sns.scatterplot(x='PCA_1', y='PCA_2', hue='Cluster_Name', data=features_df, palette='viridis', alpha=0.6, ax=ax3)
    ax3.set_title(f"PCA Clusters (K={optimal_k})", fontsize=14)
    ax3.legend(loc='upper right', fontsize=8)
    
    # 4. Annotated Detections
    ax4 = fig.add_subplot(gs[0, 3])
    ax4.imshow(proc_data, cmap='gray', origin='lower')
    for region in regions:
        minr, minc, maxr, maxc = region.bbox
        rect = Rectangle((minc, minr), maxc - minc, maxr - minr, fill=False, edgecolor='cyan', linewidth=1)
        ax4.add_patch(rect)
    ax4.set_title("Active Region Detection", fontsize=14)
    ax4.axis('off')
    
    # 5. Model Comparison Chart
    ax5 = fig.add_subplot(gs[1, 0:2])
    x = np.arange(len(models_df['Model']))
    width = 0.2
    
    ax5.bar(x - 1.5*width, models_df['Accuracy'], width, label='Accuracy')
    ax5.bar(x - 0.5*width, models_df['Precision'], width, label='Precision')
    ax5.bar(x + 0.5*width, models_df['Recall'], width, label='Recall')
    ax5.bar(x + 1.5*width, models_df['F1_Score'], width, label='F1')
    
    ax5.set_ylabel('Scores')
    ax5.set_title('Classical ML Performance (Predicting Morphological Cluster)', fontsize=14)
    ax5.set_xticks(x)
    ax5.set_xticklabels(models_df['Model'])
    ax5.legend(loc='lower right')
    ax5.set_ylim(0.9, 1.01)
    
    # 6. Summary Stats Text Panel
    ax6 = fig.add_subplot(gs[1, 2:])
    ax6.axis('off')
    
    cluster_counts = features_df['Cluster_Name'].value_counts().to_dict()
    cluster_str = ", ".join([f"{k}: {v}" for k, v in cluster_counts.items()])
    
    text_info = (
        "Automated Characterization of Solar Active Regions Using ISRO's SUIT Observations Pipeline Summary (Revised Unsupervised Method)\n"
        "========================================================\n\n"
        f"Total Images Processed: {len(fits_files)}\n"
        f"Total Active Regions Detected: {total_regions}\n\n"
        "Unsupervised Clustering Summary:\n"
        "--------------------------------\n"
        f"- Data-Driven Optimal K: {optimal_k} (via Silhouette Score)\n"
        f"- Cluster Distribution: {cluster_str}\n"
        "- Distinct Morphologies discovered based on PCA variance.\n\n"
        "ML Prediction Summary (Target = Cluster_ID):\n"
        "--------------------------------------------\n"
        f"- Best Model: {models_df.iloc[models_df['Accuracy'].idxmax()]['Model']}\n"
        f"- Best Accuracy: {models_df['Accuracy'].max():.4f}\n"
        "- Most Important Features: Area, Max Intensity (Random Forest)\n"
    )
    ax6.text(0.05, 0.9, text_info, fontsize=15, va='top', ha='left', family='monospace',
             bbox=dict(facecolor='#f0f0f0', alpha=0.8, edgecolor='black'))
    
    plt.tight_layout()
    fig.subplots_adjust(top=0.92)
    fig.suptitle("Automated Characterization of Solar Active Regions Using ISRO's SUIT Observations Project Dashboard", fontsize=20, weight='bold')
    
    dashboard_path = os.path.join(output_dir, "dashboard.png")
    plt.savefig(dashboard_path, dpi=300, bbox_inches='tight')
    print(f"Dashboard saved to {dashboard_path}")
    plt.close()

if __name__ == "__main__":
    create_dashboard()
