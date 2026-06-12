import argparse
import ants
from pathlib import Path
from typing import List, Optional
import logging
import sys

# Configure logging
def setup_logger() -> logging.Logger:
    logger = logging.getLogger("brain_preprocessing")

    # Avoid adding multiple handlers if logger already exists
    if logger.handlers:
        return logger  # prevent duplicate handlers

    logger.setLevel(logging.INFO)

    # Define logging format
    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s"
    )

    # Create logs directory if it doesn't exist
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / "registration.log"

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler 
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.propagate = False

    return logger

logger = setup_logger()

class BrainPreprocessing:
    """
    Peform N4 Bias field correction using ANTs.
    Registers NIfTI images to MNI space using ANTs registration.
    """

    def __init__(
        self,
        input_dir: str | Path,
        processed_dir: Optional[str | Path] = "./processed_dir",
    ) -> None:
        
        # Path to input images to be preprocessed
        self.input_dir = Path(input_dir)

        # Path to save processed images
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        # Pipeline stage directories
        self.biasfield_corrected_dir = self.processed_dir / "biasfield_corrected"
        self.registered_dir = self.processed_dir / "registered"
        self.transforms_dir = self.processed_dir / "transforms"

        for directory in [
                self.biasfield_corrected_dir,
                self.registered_dir,
                self.transforms_dir
            ]:
            directory.mkdir(parents=True, exist_ok=True)


        logger.info("Initialized preprocessing pipeline ...")


    def correct_n4_bias_field(
            self,
            shrink_factor: int = 4,
            convergence: dict = {"iters": [50, 50, 50, 50],"tol": 1e-07},
        ) -> List[str]:
            """
            Perform N4 bias field correction using ANTsPy.

            Args:
                shrink_factor:
                    Shrink factor for faster computation.

                convergence:
                    Dictionary containing iteration schedule.

            Returns:
                List of failed files.
            """

            nifti_files = sorted(
                f for f in self.input_dir.iterdir()
                if f.name.endswith(".nii") or f.name.endswith(".nii.gz")
            )

            if not nifti_files:
                raise ValueError(f"No NIfTI files found in {self.input_dir}")

            failed = []
            total = len(nifti_files)

            logger.info("Starting n4 bias field correction using ANTs ...")

            for i, nifti_path in enumerate(nifti_files, start=1):

                logger.info(f"Bias field correcting [{i}/{total}]: {nifti_path.name}")

                try:
                    # Read image
                    image = ants.image_read(str(nifti_path))

                    # Perform N4 correction
                    corrected_image = ants.n4_bias_field_correction(
                        image,
                        shrink_factor=shrink_factor,
                        convergence=convergence,
                        verbose=False,
                    )

                    # Save corrected image
                    ants.image_write(
                        corrected_image,
                        str(self.biasfield_corrected_dir / nifti_path.name)
                    )

                except Exception as e:
                    logger.error(
                        f"Failed N4 correction for "
                        f"{nifti_path.name}: {e}"
                    )

                    failed.append(nifti_path.name)

            logger.info(
                f"N4 correction completed: "
                f"{total - len(failed)}/{total} succeeded."
            )

            if failed:
                logger.warning(f"Failed files: {failed}")

            return failed

    def load_template(self,
                      template_path: Optional[str | Path] = None) -> ants.ANTsImage:
        """
        Load the MNI template image from disk.

        Args:
            template_path: Path to a NIfTI template file. If not provided, 
                        uses the default MNI305 template.
        Returns:
            The loaded ANTs image object.
        """

        # Use default template if none provided
        if template_path is None:
            template_path = Path("./templates/MNI152_T1_1mm.nii")
        else:
            template_path = Path(template_path)
            
        # Validate template path
        if not template_path.exists():
            raise FileNotFoundError(f"MNI template not found: {template_path}")

        logger.info(f"Loading MNI template: {template_path}")

        # Load the MNI template image using ANTs
        self.mni_template = ants.image_read(str(template_path))

        return self.mni_template

    def register(
        self,
        type_of_transform: str = "SyN",
  
    ) -> List[str]:
        """
        Register all NIfTI images in input_dir to MNI space.

        Args:
            type_of_transform: ANTs registration type. Defaults to 'SyN'.
            transforms_dir:    Directory to save transform files.
                               Defaults to input_dir/transforms.

        Returns:
            List of filenames that failed registration (empty if all succeeded).
        """
        if self.mni_template is None:
            raise RuntimeError("MNI template not loaded. Call load_template() first.")

        nifti_files = sorted(
            f for f in self.biasfield_corrected_dir.iterdir()
            if f.name.endswith(".nii") or f.name.endswith(".nii.gz")
        )

        if not nifti_files:
            raise ValueError(f"No NIfTI files found in {self.biasfield_corrected_dir}")

        failed = []
        total = len(nifti_files)

        for i, nifti_path in enumerate(nifti_files, start=1):
            logger.info(f"Registering [{i}/{total}]: {nifti_path.name}")
            try:
                moving_image = ants.image_read(str(nifti_path))

                clean_stem = nifti_path.name.replace(".nii.gz", "").replace(".nii", "")
                outprefix  = str(self.transforms_dir / clean_stem) + "_"

                transform = ants.registration(
                    fixed=self.mni_template,
                    moving=moving_image,
                    type_of_transform=type_of_transform,
                    outprefix=outprefix,
                    write_composite_transform=True,
                )

                registered_img = ants.apply_transforms(
                    fixed=self.mni_template,
                    moving=moving_image,
                    transformlist=transform["fwdtransforms"],
                )

                ants.image_write(registered_img, str(self.registered_dir / nifti_path.name))

            except Exception as e:
                logger.error(f"Failed [{i}/{total}] {nifti_path.name}: {e}")
                failed.append(nifti_path.name)

        logger.info(f"Registration completed: {total - len(failed)}/{total} succeeded.")

        if failed:
            logger.warning(f"Failed files: {failed}")

        return failed

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Preprocessing of brain NIfTI images."
    )

    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Path to the directory containing NIfTI images to register.",
    )

    parser.add_argument(
        "--processed_dir",
        type=str,
        default='./processed_dir',
        help="Path to the directory where processed images will be saved. Contains subdirectories for each pipeline stage.",
    )

    args = parser.parse_args()

    preprocessor = BrainPreprocessing(
        input_dir=args.input_dir,
        processed_dir=args.processed_dir,
    )

    preprocessor.correct_n4_bias_field()
    preprocessor.load_template()
    preprocessor.register()