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
