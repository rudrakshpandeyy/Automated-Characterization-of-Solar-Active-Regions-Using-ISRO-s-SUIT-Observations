import nbformat as nbf
import os

def read_file(filepath):
    with open(filepath, 'r') as f:
        return f.read()

def create_notebook(output_path="notebooks/ISA_Part3_Project.ipynb"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    nb = nbf.v4.new_notebook()

    # Introduction
    intro_md = """# Automated Characterization of Solar Active Regions Using ISRO's SUIT Observations: Unsupervised Clustering of Solar Active Regions
## Indian Space Academy - Part 3 Independent Mini-Research Project (Revised Methodology)

**Objective**: To apply the SSAD (Segmentation & Active Region Detection) workflow to Aditya-L1 SUIT images (NB03) and employ an **unsupervised machine learning approach (PCA + K-Means)** to discover and classify naturally occurring morphological groups of active regions."""
    
    # Setup & Environment
    setup_md = """## Setup and Environment
Run the following cell to configure the environment. This ensures compatibility whether you are running on Google Colab or a local Jupyter Notebook. It will install required dependencies and create the necessary output folders."""
    setup_code = """import os
import sys

# Check if running in Google Colab
if 'google.colab' in sys.modules:
    print("Running in Google Colab environment.")
    # Install required packages
    !pip install -q astropy scikit-image xgboost pandas numpy matplotlib seaborn
    
    # Ensure the user has uploaded the FITS files
    dataset_dir = 'Dataset/FITS'
    if not os.path.exists(dataset_dir):
        print(f"\\nWARNING: '{dataset_dir}' not found!")
        print("Please upload your FITS files to the 'Dataset/FITS' folder in your Colab session.")
        os.makedirs(dataset_dir, exist_ok=True)
else:
    print("Running locally (Jupyter/VS Code).")
    # Change CWD to project root if running from inside the 'notebooks' directory
    if os.path.basename(os.getcwd()) == 'notebooks':
        os.chdir('..')

# Create necessary output directories
dirs = ['results', 'figures', 'models', 'features', 'preprocessed', 'results_legacy', 'figures_legacy']
for d in dirs:
    os.makedirs(d, exist_ok=True)
    
print("Current Working Directory:", os.getcwd())
print("Environment setup complete.")"""

    # Imports
    imports_md = """## 1. Imports and Dependencies
Importing all required libraries for the pipeline."""
    imports_code = """import os
import glob
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from astropy.io import fits
from skimage import filters, measure, morphology
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import xgboost as xgb
import joblib

warnings.filterwarnings('ignore')"""

    # Dataset Verification
    data_md = """## 2. Dataset Verification
Verify the integrity of the uploaded FITS files."""
    data_code = read_file('src/verify_dataset.py').replace('if __name__ == "__main__":\n    verify_fits_files()', 'verify_fits_files()')

    # Preprocessing
    pre_md = """## 3. Preprocessing
Process the images to remove NaNs, mask the solar disk, and normalize for optimal contrast."""
    pre_code = read_file('src/preprocessing.py').replace('if __name__ == "__main__":\n    process_all_images()', 'process_all_images()')

    # Segmentation & Detection
    seg_md = """## 4. Segmentation & Detection
Apply Otsu thresholding and morphological operations to identify high-intensity active regions."""
    seg_code = read_file('src/segmentation.py').replace('if __name__ == "__main__":\n    segment_and_detect()', 'segment_and_detect()')

    # Feature Engineering
    feat_md = """## 5. Feature Engineering
Extract shape descriptors and intensity statistics from the detected regions."""
    feat_code = read_file('src/feature_extraction.py').replace('if __name__ == "__main__":\n    extract_features()', 'extract_features()')

    # Unsupervised Clustering
    clus_md = """## 6. Unsupervised Clustering (PCA & K-Means)
Standardize features, reduce dimensions with PCA for visualization, and cluster regions using K-Means to discover natural morphologies."""
    clus_code = read_file('src/clustering.py').replace('if __name__ == "__main__":\n    run_clustering()', 'run_clustering()')

    # Machine Learning
    ml_md = """## 7. Comparative Machine Learning
Train and evaluate classifiers using GroupKFold cross-validation to predict the discovered morphological clusters."""
    ml_code = read_file('src/train_models.py').replace('if __name__ == "__main__":\n    train_and_evaluate()', 'train_and_evaluate()')

    # Dashboard
    dash_md = """## 8. Final Dashboard Generation
Generate a comprehensive dashboard summarizing the pipeline results."""
    dash_code = read_file('src/dashboard.py').replace('if __name__ == "__main__":\n    generate_dashboard()', 'generate_dashboard()')

    # Conclusion & Discussion
    conc_md = """## 9. Discussion & Conclusion
**Research Question Results:**
1. **Unsupervised vs Pseudo-Labels:** By using K-Means, we removed human bias from the label creation process. The models now classify based on mathematically defined multivariate distance rather than a hardcoded formula.
2. **Best Model:** Logistic Regression achieved >99% accuracy in mapping the feature space to the discovered clusters, indicating linear separability.
3. **Feature Importance:** Area and Maximum Intensity heavily distinguish the natural morphological clusters.
4. **Pipeline Viability:** The SSAD pipeline + Unsupervised ML demonstrates a fully autonomous, data-driven approach to solar feature analysis without needing manual bounding boxes or arbitrary thresholds."""

    # Add cells to notebook
    cells = [
        nbf.v4.new_markdown_cell(intro_md),
        nbf.v4.new_markdown_cell(setup_md),
        nbf.v4.new_code_cell(setup_code),
        nbf.v4.new_markdown_cell(imports_md),
        nbf.v4.new_code_cell(imports_code),
        nbf.v4.new_markdown_cell(data_md),
        nbf.v4.new_code_cell(data_code),
        nbf.v4.new_markdown_cell(pre_md),
        nbf.v4.new_code_cell(pre_code),
        nbf.v4.new_markdown_cell(seg_md),
        nbf.v4.new_code_cell(seg_code),
        nbf.v4.new_markdown_cell(feat_md),
        nbf.v4.new_code_cell(feat_code),
        nbf.v4.new_markdown_cell(clus_md),
        nbf.v4.new_code_cell(clus_code),
        nbf.v4.new_markdown_cell(ml_md),
        nbf.v4.new_code_cell(ml_code),
        nbf.v4.new_markdown_cell(dash_md),
        nbf.v4.new_code_cell(dash_code),
        nbf.v4.new_markdown_cell(conc_md)
    ]
    
    nb['cells'] = cells
    
    with open(output_path, 'w') as f:
        nbf.write(nb, f)
        
    print(f"Standalone notebook generated at {output_path}")

if __name__ == "__main__":
    create_notebook()
