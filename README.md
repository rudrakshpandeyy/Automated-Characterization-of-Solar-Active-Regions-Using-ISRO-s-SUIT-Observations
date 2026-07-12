# Automated Characterization of Solar Active Regions Using ISRO's SUIT Observations

This repository contains the complete pipeline for the automated segmentation, feature extraction, and unsupervised morphological clustering of solar active regions from Aditya-L1 SUIT NB03 FITS imagery.

## Folder Structure

- `Dataset/` : Contains the raw Level-1 FITS images (to be uploaded by the user).
- `notebooks/` : Contains the standalone Jupyter Notebook (`ISA_Part3_Project.ipynb`) which includes the entire pipeline.
- `src/` : Python source code modules for the pipeline.
- `results/`, `figures/`, `features/`, `models/` : Output directories created automatically by the pipeline.

## Required Packages

To run the pipeline locally, you will need the following Python packages (also listed in `requirements.txt`):
- `astropy`
- `scikit-image`
- `scikit-learn`
- `xgboost`
- `pandas`
- `numpy`
- `matplotlib`
- `seaborn`

## How to Run in Google Colab

1. Open [Google Colab](https://colab.research.google.com/).
2. Click **File -> Upload notebook** and upload the `notebooks/ISA_Part3_Project.ipynb` file.
3. In the Colab sidebar, click on the **Files** folder icon.
4. Create a folder named `Dataset` and inside it, a folder named `FITS`. (Path should look like `/content/Dataset/FITS`).
5. Upload your raw `.fits` files into the `/content/Dataset/FITS` directory.
6. Run the first **Setup and Environment** cell. It will automatically detect Colab, install the required packages (like `astropy` and `xgboost`), and set up the output directories.
7. Run the remaining cells sequentially to execute the pipeline from start to finish.

## How to Run Locally (Jupyter Notebook / VS Code)

1. Clone or download the repository to your local machine.
2. Ensure you have Python 3.8+ installed.
3. Install the dependencies using the terminal:
   ```bash
   pip install -r requirements.txt
   ```
4. Place your raw `.fits` files in the `Dataset/FITS` directory at the root of the project.
5. Open `notebooks/ISA_Part3_Project.ipynb` in VS Code or Jupyter Notebook.
6. Run the **Setup and Environment** cell. It will detect the local environment, adjust the working directory to the project root, and ensure output folders exist.
7. Run the remaining cells sequentially.

## Expected Outputs

Running the notebook or the `main.py` pipeline will generate:
- **`features/`**: `features.csv` (15 extracted features per region) and `clustered_features.csv` (regions with their assigned K-Means cluster).
- **`figures/`**: Visualizations of the clustering process (PCA scatter plots, feature distributions, Silhouette scores) and Machine Learning results (Confusion Matrices, Feature Importance).
- **`models/`**: Pickled `.pkl` files of the trained classifiers and standard scaler.
- **`results/`**: A generated summary `dashboard.png` and `model_comparison.csv` detailing GroupKFold cross-validation metrics.
