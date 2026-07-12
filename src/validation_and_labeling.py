import os
import glob
import re
import pandas as pd
import numpy as np

def validate_and_label(features_csv="features/features.csv", noaa_dir="Dataset/NOAA", output_dir="features", results_dir="results"):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    
    # 1. Parse NOAA text files
    noaa_files = glob.glob(os.path.join(noaa_dir, "*SRS.txt"))
    noaa_data = {}
    
    for file_path in noaa_files:
        filename = os.path.basename(file_path)
        # Extract date from filename (e.g. 20241005SRS.txt -> 2024-10-05)
        match = re.search(r"(\d{4})(\d{2})(\d{2})SRS", filename)
        if match:
            date_str = f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
            with open(file_path, 'r') as f:
                content = f.read()
                # Count regions in Section I (Regions with Sunspots)
                # Find lines that start with a 4-digit number like 3839
                ar_matches = re.findall(r"^\s*(\d{4})\s+[NS]\d{2}[EW]\d{2}", content, re.MULTILINE)
                noaa_data[date_str] = len(set(ar_matches))
                
    # Create validation report
    with open(os.path.join(results_dir, "validation_report.md"), "w") as f:
        f.write("# Validation & Labeling Report\n\n")
        f.write("## NOAA Validation\n")
        f.write("The following number of active regions were reported by NOAA (Note: SRS files report previous day's observations):\n")
        for date, count in sorted(noaa_data.items()):
            f.write(f"- {date}: {count} regions\n")
            
        f.write("\n## Labeling Strategy\n")
        f.write("Due to the lack of WCS headers for exact heliocentric coordinate mapping, we use a pseudo-labeling strategy. ")
        f.write("We compute an `Activity_Score` based on the normalized Area and Maximum Intensity of each region. ")
        f.write("The Activity Score is calculated as: `(Norm_Area * 0.5) + (Norm_Max_Intensity * 0.5)`. ")
        f.write("Regions are classified into 3 classes:\n")
        f.write("- Class 0 (Low Activity): Score < 33rd percentile\n")
        f.write("- Class 1 (Medium Activity): 33rd <= Score < 66th percentile\n")
        f.write("- Class 2 (High Activity): Score >= 66th percentile\n\n")
        
    # 2. Generate Labels for Machine Learning
    if not os.path.exists(features_csv):
        print(f"Features file not found at {features_csv}!")
        return
        
    df = pd.read_csv(features_csv)
    if df.empty:
        print("Features dataframe is empty!")
        return
        
    # Normalize Area and Max Intensity for score computation
    area_norm = (df['Area'] - df['Area'].min()) / (df['Area'].max() - df['Area'].min() + 1e-8)
    intensity_norm = (df['Max_Intensity'] - df['Max_Intensity'].min()) / (df['Max_Intensity'].max() - df['Max_Intensity'].min() + 1e-8)
    
    # Compute Activity Score
    df['Activity_Score'] = (area_norm * 0.5) + (intensity_norm * 0.5)
    
    # Quantile-based labeling (3 classes)
    q33 = df['Activity_Score'].quantile(0.33)
    q66 = df['Activity_Score'].quantile(0.66)
    
    def assign_label(score):
        if score < q33:
            return 0 # Low
        elif score < q66:
            return 1 # Medium
        else:
            return 2 # High
            
    df['Label'] = df['Activity_Score'].apply(assign_label)
    
    # Save labeled dataset
    labeled_csv = os.path.join(output_dir, "labeled_features.csv")
    df.to_csv(labeled_csv, index=False)
    
    # Append label summary to report
    with open(os.path.join(results_dir, "validation_report.md"), "a") as f:
        f.write("## Label Distribution\n")
        counts = df['Label'].value_counts().sort_index()
        for label_idx, count in counts.items():
            f.write(f"- Class {label_idx}: {count} regions\n")
            
    print(f"Validation and labeling complete. Saved labeled dataset to {labeled_csv}.")

if __name__ == "__main__":
    print("Starting validation and labeling...")
    validate_and_label()
    print("Validation and labeling complete.")
