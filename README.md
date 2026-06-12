# Brain-Tissue-Segmentation

Main components:
- Data preparation:
  * Convert DICOM to NIfTI (SPM12 / dcm2niix)
  * N4 bias field correction (ANTsPy)
  * Normalise intensities to [0,1]
  * Register all images to MNI152 space using SyN non‑linear registration
- Label generation:
  * Use Vol2Brain segmentations as reference (7 tissue classes + background)
  * Post‑processing: merge class 8 (white matter lesions) into class 3
  * Reproducibility test: CV < 0.06% across 10 runs
- Model architecture:
  * 3D U‑Net implemented with MONAI
  * Input: 1 channel (T1), output: 8 channels
  * Channels: (16,32,64,128,256), strides=(2,2,2,2), dropout=0.2
- Training strategy:
  * Dataset: 875 T1‑weighted images (579 healthy, 296 patients)
  * Split: 80% training, 20% validation
  * Loss: DiceCELoss (softmax + one‑hot)
  * Data augmentation: random rotations, elastic deformations, intensity shifts, contrast adjustments
  * Early stopping (patience=50, min_delta=0.01)
- Results:
  * Validation mean Dice = 0.900
  * High volumetric agreement with Vol2Brain for most tissues (p > 0.05 for GM, WM, CSF)
- Inference & volumetry:
  * Generate tissue‑wise volume reports (CSV)
  * Estimate total intracranial volume (TIV) via ANTsPyNet
- Scripts included:
  * organize_files – dataset structuring and mask correction
  * correct_mask – relabel lesions (class 8 → class 3)
  * train_model – U‑Net training with MONAI
  * infer_model – batch segmentation of new T1 images
  * tiv_estimation – compute TIV for normalisation

The model is intended to provide reproducible, platform‑independent
brain volumetry for SCA2 and other neurodegenerative conditions.

Co‑authored‑by: Evelio R. González Dalmau, Raidel Herrera Pereda, Israel Reyes Molina
