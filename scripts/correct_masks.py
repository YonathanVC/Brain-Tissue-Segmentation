from pathlib import Path
import numpy as np
from monai.transforms import LoadImage, SaveImage 
from tqdm import tqdm


def correct_labels(label_dir, output_dir):
    # Convert to Path objects if they aren't already
    label_dir = Path(label_dir)
    output_dir = Path(output_dir)
    
    # Verify input directory exists
    if not label_dir.exists():
        raise FileNotFoundError(f"Input directory {label_dir} does not exist")
    
    # Create output directory if needed
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all matching files (case insensitive)
    files = list(label_dir.glob('*.nii.gz'))
    
    if len(files) == 0:
        available_files = list(label_dir.glob('*.nii.gz'))
        raise FileNotFoundError(
            f"No NIfTI files found in {label_dir}. Available files:\n"
            f"{available_files}"
        )
    
    loader = LoadImage(image_only=False)
    saver = SaveImage(output_dir=str(output_dir), output_postfix="", resample=False, separate_folder=False,print_log=False)
    
    for file_path in tqdm(files, desc="Correcting labels"):
        try:
            img, meta = loader(str(file_path))
            data = img.astype(np.uint8)
            data[data == 8] = 3  # Merge label 8 into 3
            saver(data, meta)
        except Exception as e:
            print(f"Failed to process {file_path.name}: {str(e)}")

if __name__ == "__main__":
    
    labels_dir = "D:\\MONAI\\brain_imaging_cneuro\\Brain_Tissue_Segmentation\\cleaned_data\\Labels"  
    output_dir = "D:\\MONAI\\brain_imaging_cneuro\\Brain_Tissue_Segmentation\\cleaned_data\\Corrected_Labels"
    
    correct_labels(label_dir=labels_dir, output_dir = output_dir)