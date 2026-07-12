import sys
import os

sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from src.verify_dataset import verify_dataset
from src.preprocessing import process_dataset
from src.segmentation import segment_dataset
from src.detection import detect_regions
from src.feature_extraction import extract_features
from src.clustering import clustering_pipeline
from src.train_models import train_and_evaluate
from src.dashboard import create_dashboard

def main():
    print("="*50)
    print("Automated Characterization of Solar Active Regions Using ISRO's SUIT Observations")
    print("="*50)
    
    print("\n[1/8] Verifying Dataset...")
    ok = verify_dataset()
    if not ok:
        print("Warning: Corrupted files found. See results/dataset_verification.md")
        
    print("\n[2/8] Preprocessing Images...")
    process_dataset()
    
    print("\n[3/8] Segmenting Active Regions...")
    segment_dataset()
    
    print("\n[4/8] Detecting & Extracting Regions...")
    detect_regions()
    
    print("\n[5/8] Engineering Features...")
    extract_features()
    
    print("\n[6/8] Discovering Morphologies via Unsupervised Clustering...")
    clustering_pipeline()
    
    print("\n[7/8] Training and Evaluating ML Models...")
    train_and_evaluate()
    
    print("\n[8/8] Generating Dashboard...")
    create_dashboard()
    
    print("\n" + "="*50)
    print("Pipeline Execution Complete! Check 'results/' and 'figures/' directories.")
    print("="*50)

if __name__ == "__main__":
    main()
