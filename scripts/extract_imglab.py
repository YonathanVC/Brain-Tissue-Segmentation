from pathlib import Path
import shutil
from tqdm import tqdm
import sys

def organize_files(source_dir, images_dir, labels_dir):
    """
    Organize brain volume files into Images and Labels directories with progress tracking.
    
    Args:
        source_dir: Path to directory containing subfolders with .nii.gz files
        images_dir: Destination directory for T1-weighted images (mni_t1_job)
        labels_dir: Destination directory for tissue labels (mni_tissues_job)
    
    Returns:
        Tuple: (success_count, error_count)
    """
    source_path = Path(source_dir)
    success_count = 0
    error_count = 0
    
    # Create target directories
    Path(images_dir).mkdir(parents=True, exist_ok=True)
    Path(labels_dir).mkdir(parents=True, exist_ok=True)
    
    # Get list of subfolders first for accurate progress bar
    subfolders = [f for f in source_path.iterdir() if f.is_dir()]
    
    # Initialize progress bar
    with tqdm(subfolders, desc="Organizing files", unit="folder", 
              bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]") as progress_bar:
        
        for subfolder in progress_bar:
            try:
                files_processed = 0
                progress_bar.set_postfix({"current": subfolder.name})
                
                # Look for our target files
                for file in subfolder.iterdir():
                    try:
                        if file.is_file():
                            if "mni_t1_job" in file.name.lower():
                                dest = Path(images_dir) / f"{subfolder.name}.nii.gz"
                                shutil.copy2(file, dest)
                                files_processed += 1
                            elif "mni_tissues_job" in file.name.lower():
                                dest = Path(labels_dir) / f"{subfolder.name}.nii.gz"
                                shutil.copy2(file, dest)
                                files_processed += 1
                                
                    except PermissionError as e:
                        print(f"\nPermission error copying {file}: {e}", file=sys.stderr)
                        error_count += 1
                    except shutil.SameFileError:
                        print(f"\nSkipping {file} - same file already exists", file=sys.stderr)
                        error_count += 1
                    except Exception as e:
                        print(f"\nUnexpected error with {file}: {e}", file=sys.stderr)
                        error_count += 1
                
                if files_processed > 0:
                    success_count += 1
                else:
                    print(f"\nNo matching files found in {subfolder}", file=sys.stderr)
                    error_count += 1
                    
            except Exception as e:
                print(f"\nError processing folder {subfolder}: {e}", file=sys.stderr)
                error_count += 1
    
    print(f"\nOperation complete. Successfully processed {success_count} folders with {error_count} errors.")
    return success_count, error_count

if __name__=="__main__":
                        
    volumes_dir = "D:\\MONAI\\brain_imaging_cneuro\\Brain_Tissue_Segmentation\\unzipped" 
    images_dir = "D:\\MONAI\\brain_imaging_cneuro\\Brain_Tissue_Segmentation\\cleaned_data\\Images"
    labels_dir = "D:\\MONAI\\brain_imaging_cneuro\\Brain_Tissue_Segmentation\\cleaned_data\\Labels"

    organize_files(volumes_dir, images_dir, labels_dir)