from tqdm import tqdm
import zipfile
from pathlib import Path
import sys
import shutil

def unzip_to_named_folders(source_dir, output_dir):
    """
    Unzip files to folders named after each zip file with strict error handling.
    Any partial extraction is considered a failure.
    
    Args:
        source_dir: Directory containing zip files
        output_dir: Parent directory where individual folders will be created
        
    Returns:
        tuple: (success_count, error_count, skipped_count)
    """
    source_path = Path(source_dir)
    output_path = Path(output_dir)
    
    # Initialize counters
    success_count = 0
    error_count = 0
    skipped_count = 0
    
    # Create output directory if it doesn't exist
    try:
        output_path.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        print(f"❌ Failed to create output directory: {e}", file=sys.stderr)
        return (0, 1, 0)
    
    # Get list of zip files first for accurate progress bar
    zip_files = list(source_path.glob('*.zip'))
    if not zip_files:
        print("⚠️ No ZIP files found in the source directory")
        return (0, 0, 0)
    
    # Configure progress bar
    with tqdm(
        zip_files,
        desc="Unzipping files",
        unit="file",
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]"
    ) as progress_bar:
        
        for zip_file in progress_bar:
            try:
                # Update progress bar with current file being processed
                progress_bar.set_postfix(file=zip_file.name[:20])
                
                # Create folder name (without .zip extension)
                folder_name = zip_file.stem
                target_folder = output_path / folder_name
                
                # Skip if target folder already exists and isn't empty
                if target_folder.exists() and any(target_folder.iterdir()):
                    skipped_count += 1
                    progress_bar.write(f"⏩ Skipped (already exists): {zip_file.name}")
                    continue
                
                # Create target folder
                try:
                    target_folder.mkdir(exist_ok=True)
                except Exception as e:
                    raise RuntimeError(f"Failed to create target folder: {e}")
                
                # Verify zip file integrity first
                if not zipfile.is_zipfile(zip_file):
                    raise zipfile.BadZipFile("Not a valid ZIP file")
                
                # Track extraction success
                extraction_success = True
                error_messages = []
                
                # Extract zip contents
                with zipfile.ZipFile(zip_file, 'r') as z:
                    file_list = z.namelist()
                    for file in file_list:
                        try:
                            z.extract(file, target_folder)
                        except Exception as e:
                            extraction_success = False
                            error_msg = f"Failed to extract {file}: {str(e)}"
                            error_messages.append(error_msg)
                            # Clean up partially extracted files
                            try:
                                extracted_file = target_folder / file
                                if extracted_file.exists():
                                    if extracted_file.is_file():
                                        extracted_file.unlink()
                                    else:
                                        shutil.rmtree(extracted_file)
                            except Exception:
                                pass
                
                if extraction_success:
                    success_count += 1
                    #progress_bar.write(f"✅ Successfully extracted: {zip_file.name}")
                else:
                    error_count += 1
                    # Clean up target folder if extraction failed
                    try:
                        if target_folder.exists():
                            shutil.rmtree(target_folder)
                    except Exception:
                        pass
                    progress_bar.write(f"❌ Failed to extract: {zip_file.name}")
                    for msg in error_messages:
                        progress_bar.write(f"    - {msg}")
            
            except zipfile.BadZipFile as e:
                error_count += 1
                progress_bar.write(f"❌ Bad ZIP file: {zip_file.name} - {e}")
            except PermissionError as e:
                error_count += 1
                progress_bar.write(f"❌ Permission error: {zip_file.name} - {e}")
            except Exception as e:
                error_count += 1
                progress_bar.write(f"❌ Unexpected error with {zip_file.name}: {e}")
    
    # Summary
    print("\n" + "="*50)
    print(f"Extraction complete:")
    print(f"  Successfully extracted: {success_count}")
    print(f"  Failed: {error_count}")
    print(f"  Skipped (already exists): {skipped_count}")
    print("="*50 + "\n")
    
    return (success_count, error_count, skipped_count)

            
if __name__=="__main__":

    source_dir = "D:\\MONAI\\brain_imaging_cneuro\\Brain_Tissue_Segmentation\\data"
    output_dir = "D:\\MONAI\\brain_imaging_cneuro\\Brain_Tissue_Segmentation\\unzipped"
    
    unzip_to_named_folders(source_dir=source_dir,output_dir=output_dir)

