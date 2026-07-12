import os
import glob
import pandas as pd
import numpy as np
from astropy.io import fits

def verify_dataset(dataset_dir="Dataset/FITS", output_dir="results"):
    os.makedirs(output_dir, exist_ok=True)
    fits_files = glob.glob(os.path.join(dataset_dir, "*.fits"))
    
    if not fits_files:
        print(f"No FITS files found in {dataset_dir}!")
        return

    results = []
    
    for file_path in fits_files:
        filename = os.path.basename(file_path)
        try:
            with fits.open(file_path) as hdul:
                # FITS files might have data in PrimaryHDU (0) or ImageHDU (1)
                # SUIT typically has it in extensions if it's compressed, or primary
                hdu = hdul[0]
                if hdu.data is None and len(hdul) > 1:
                    hdu = hdul[1]
                
                header = hdu.header
                data = hdu.data
                
                date_obs = header.get("DATE-OBS", "UNKNOWN")
                filt = header.get("FILTER", "UNKNOWN")
                level = header.get("LEVEL", "UNKNOWN")
                
                if data is not None:
                    shape = str(data.shape)
                    nan_count = np.isnan(data).sum()
                    mean_val = np.nanmean(data)
                    status = "OK"
                else:
                    shape = "None"
                    nan_count = -1
                    mean_val = np.nan
                    status = "No Data"
                    
                results.append({
                    "Filename": filename,
                    "Status": status,
                    "DATE-OBS": date_obs,
                    "FILTER": filt,
                    "LEVEL": level,
                    "Shape": shape,
                    "NaN_Count": nan_count,
                    "Mean_Intensity": mean_val
                })
        except Exception as e:
            results.append({
                "Filename": filename,
                "Status": f"CORRUPTED ({e})",
                "DATE-OBS": "N/A",
                "FILTER": "N/A",
                "LEVEL": "N/A",
                "Shape": "N/A",
                "NaN_Count": "N/A",
                "Mean_Intensity": "N/A"
            })
            
    df = pd.DataFrame(results)
    
    # Sort by date for better chronological reading
    df = df.sort_values("DATE-OBS").reset_index(drop=True)
    
    # Save CSV
    csv_path = os.path.join(output_dir, "dataset_verification.csv")
    df.to_csv(csv_path, index=False)
    
    # Save Markdown
    md_path = os.path.join(output_dir, "dataset_verification.md")
    with open(md_path, "w") as f:
        f.write("# Dataset Verification Report\n\n")
        f.write(f"**Total Files Checked:** {len(fits_files)}\n\n")
        
        corrupted = df[df["Status"].str.contains("CORRUPTED", na=False)]
        if not corrupted.empty:
            f.write("## ⚠️ Corrupted Files Found\n")
            for _, row in corrupted.iterrows():
                f.write(f"- {row['Filename']}: {row['Status']}\n")
            f.write("\n")
        else:
            f.write("## ✅ No Corrupted Files\nAll files were read successfully.\n\n")
            
        f.write("## File Details\n")
        f.write(df.to_markdown(index=False))
        f.write("\n")
        
    print(f"Dataset verification complete. Found {len(fits_files)} files. Saved reports to {output_dir}.")
    
    # Return status: True if no corrupted files
    return corrupted.empty

if __name__ == "__main__":
    verify_dataset()
