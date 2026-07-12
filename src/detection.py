import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from astropy.io import fits
from skimage.measure import label, regionprops, find_contours

def detect_regions(processed_dir="processed", masks_dir="masks", output_dir="results", figs_dir="figures"):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(figs_dir, exist_ok=True)
    
    processed_files = glob.glob(os.path.join(processed_dir, "*.fits"))
    
    all_regions = []
    
    for file_path in processed_files:
        filename = os.path.basename(file_path)
        mask_filename = filename.replace('.fits', '_mask.npy')
        mask_path = os.path.join(masks_dir, mask_filename)
        
        if not os.path.exists(mask_path):
            print(f"Mask missing for {filename}, skipping.")
            continue
            
        try:
            with fits.open(file_path) as hdul:
                data_norm = hdul[0].data
                date_obs = hdul[0].header.get('DATE-OBS', 'UNKNOWN')
                
            mask = np.load(mask_path)
            
            labeled = label(mask)
            regions = regionprops(labeled)
            
            # Prepare plotting
            fig, ax = plt.subplots(figsize=(10, 10))
            ax.imshow(data_norm, cmap='gray', origin='lower')
            ax.set_title(f'Detected Active Regions\n{filename}')
            
            # Find contours for drawing
            contours = find_contours(mask, 0.5)
            for contour in contours:
                ax.plot(contour[:, 1], contour[:, 0], linewidth=1.5, color='red')
            
            for i, region in enumerate(regions):
                region_id = f"{filename.split('_')[5]}_AR_{i+1}" # using timestamp part of filename
                
                # Bounding box
                minr, minc, maxr, maxc = region.bbox
                
                # Add region data
                all_regions.append({
                    "Filename": filename,
                    "DATE-OBS": date_obs,
                    "Region_ID": region_id,
                    "Centroid_Y": region.centroid[0],
                    "Centroid_X": region.centroid[1],
                    "BBox_MinY": minr,
                    "BBox_MinX": minc,
                    "BBox_MaxY": maxr,
                    "BBox_MaxX": maxc,
                    "Pixel_Area": region.area
                })
                
                # Draw bounding box
                rect = Rectangle((minc, minr), maxc - minc, maxr - minr,
                                 fill=False, edgecolor='cyan', linewidth=1.5)
                ax.add_patch(rect)
                
                # Annotate ID
                ax.text(maxc + 2, maxr, str(i+1), color='yellow', fontsize=10, weight='bold')
                
            ax.axis('off')
            fig_path = os.path.join(figs_dir, filename.replace('.fits', '_det.png'))
            plt.savefig(fig_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            
        except Exception as e:
            print(f"Error detecting regions for {filename}: {e}")
            
    df = pd.DataFrame(all_regions)
    if not df.empty:
        df.to_csv(os.path.join(output_dir, "detected_regions.csv"), index=False)
        print(f"Extracted {len(df)} active regions across {len(processed_files)} images.")
    else:
        print("No regions detected in any image.")

if __name__ == "__main__":
    print("Starting active region detection...")
    detect_regions()
    print("Detection complete.")
