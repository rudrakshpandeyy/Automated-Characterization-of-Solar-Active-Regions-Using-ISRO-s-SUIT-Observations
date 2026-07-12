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
