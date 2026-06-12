from pathlib import Path
import argparse
import logging
import sys

import ants
import antspynet
import pandas as pd


# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------

def setup_logger() -> logging.Logger:

    logger = logging.getLogger("tiv_estimation")

    # Avoid duplicate handlers
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s"
    )

    # Create logs directory
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / "extraction.log"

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


# -----------------------------------------------------------------------------
# TIV Estimator
# -----------------------------------------------------------------------------

class TIVEstimator:

    def __init__(
        self,
        dataset_dir: Path,
        seg_dir: Path
    ):

        self.dataset_dir = Path(dataset_dir)
        self.seg_dir = Path(seg_dir)

        # Validate input directory
        if not self.dataset_dir.exists():
            raise FileNotFoundError(
                f"Dataset directory does not exist: "
                f"{self.dataset_dir}"
            )

        # Create output directory
        self.seg_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    def estimate_tiv(self):
        """
        Estimate Total Intracranial Volume (TIV)
        for all images in dataset_dir.
        """

        # ---------------------------------------------------------------------
        # Get input images
        # ---------------------------------------------------------------------

        datalist = sorted(
            self.dataset_dir.glob("*.nii.gz")
        )

        if not datalist:
            logger.error(
                f"No .nii.gz files found in: "
                f"{self.dataset_dir}"
            )
            return

        logger.info(
            f"Found {len(datalist)} images."
        )

        # ---------------------------------------------------------------------
        # Process all subjects
        # ---------------------------------------------------------------------

        for idx, img_path in enumerate(datalist, start=1):

            try:

                logger.info(
                    f"[{idx}/{len(datalist)}] "
                    f"Processing: {img_path.name}"
                )

                # -------------------------------------------------------------
                # Subject name
                # -------------------------------------------------------------

                subject_name = img_path.name.replace(
                    ".nii.gz",
                    ""
                )

                # -------------------------------------------------------------
                # Subject output directory
                # -------------------------------------------------------------

                subject_dir = (
                    self.seg_dir / subject_name
                )

                subject_dir.mkdir(
                    parents=True,
                    exist_ok=True
                )

                # -------------------------------------------------------------
                # Output paths
                # -------------------------------------------------------------

                output_path = (
                    subject_dir /
                    f"{subject_name}_tiv.nii.gz"
                )

                csv_path = (
                    subject_dir /
                    f"{subject_name}_tiv.csv"
                )

                # -------------------------------------------------------------
                # Read image
                # -------------------------------------------------------------

                logger.info(
                    f"Reading image: {img_path.name}"
                )

                t1 = ants.image_read(str(img_path))

                # -------------------------------------------------------------
                # Brain extraction
                # -------------------------------------------------------------

                logger.info(
                    f"Running brain extraction..."
                )

                probability_mask = antspynet.brain_extraction(
                    t1,
                    modality="t1",
                    verbose=False
                )

                # Convert probability map to binary mask
                seg = ants.threshold_image(
                    probability_mask,
                    low_thresh=0.5,
                    high_thresh=1.0,
                    inval=1,
                    outval=0
                )

                # -------------------------------------------------------------
                # Label statistics
                # -------------------------------------------------------------

                etiv_df = ants.label_stats(t1, seg)

                # -------------------------------------------------------------
                # Extract TIV
                # -------------------------------------------------------------

                tiv_rows = etiv_df.loc[
                    etiv_df["LabelValue"] == 1.0
                ]

                if tiv_rows.empty:

                    logger.error(
                        f"No TIV label found for "
                        f"{img_path.name}"
                    )

                    continue

                tiv = tiv_rows["Volume"].iloc[0]

                logger.info(
                    f"TIV = {tiv:.2f} mm³"
                )

                # -------------------------------------------------------------
                # Replace label
                # -------------------------------------------------------------

                etiv_df.loc[
                    etiv_df["LabelValue"] == 1.0,
                    "LabelValue"
                ] = 133

                # -------------------------------------------------------------
                # Add region names
                # -------------------------------------------------------------

                label_idx = etiv_df.columns.get_loc(
                    "LabelValue"
                )

                etiv_df.insert(
                    loc=label_idx + 1,
                    column="Name",
                    value=""
                )

                etiv_df.loc[
                    etiv_df["LabelValue"] == 0,
                    "Name"
                ] = "background"

                etiv_df.loc[
                    etiv_df["LabelValue"] == 133,
                    "Name"
                ] = "TIV"

                # -------------------------------------------------------------
                # Save CSV
                # -------------------------------------------------------------

                etiv_df.to_csv(
                    csv_path,
                    index=False
                )

                logger.info(
                    f"CSV written to: {csv_path}"
                )

                # -------------------------------------------------------------
                # Save segmentation
                # -------------------------------------------------------------

                ants.image_write(
                    seg,
                    str(output_path)
                )

                logger.info(
                    f"Segmentation written to: "
                    f"{output_path}"
                )

            except Exception as e:

                logger.exception(
                    f"Failed processing "
                    f"{img_path.name}: {e}"
                )

        logger.info(
            "TIV extraction completed."
        )

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Estimate Total Intracranial Volume (TIV) "
            "from T1 MRI images."
        )
    )

    parser.add_argument(
        "--dataset_dir",
        type=Path,
        required=True,
        help="Directory containing input .nii.gz files"
    )

    parser.add_argument(
        "--seg_dir",
        type=Path,
        default="./segm_dir",
        help=(
            "Directory containing segmentation outputs "
            "and CSV files"
        )
    )

    args = parser.parse_args()

    extractor = TIVEstimator(
        dataset_dir=args.dataset_dir,
        seg_dir=args.seg_dir
    )

    extractor.estimate_tiv()
