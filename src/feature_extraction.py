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
