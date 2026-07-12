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
