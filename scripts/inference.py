from pathlib import Path
import sys
import logging
import argparse
import torch
from typing import Dict, List, Union, Optional
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Resized,
    NormalizeIntensityd,
    Activationsd,
    Invertd,
    AsDiscreted,
    SaveImaged,
    KeepLargestConnectedComponentd,
    Orientationd
)
from monai.handlers import (
    StatsHandler, CheckpointLoader
)
from monai.networks.nets import UNet,SegResNet
from monai.data import Dataset, DataLoader
from monai.inferers import SimpleInferer
from extract_tissue_stats import get_stats
from monai.engines import SupervisedEvaluator
from monai.inferers import SlidingWindowInferer, SimpleInferer
from monai.utils import set_determinism
from torchinfo import summary


# Configure logging
def setup_logger() -> logging.Logger:
    logger = logging.getLogger("tumor_training")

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

    log_file = log_dir / "inference.log"

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler 
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.propagate = False

    # Silence external libraries
    logging.getLogger("monai").setLevel(logging.WARNING)
    logging.getLogger("ignite").setLevel(logging.WARNING)
    logging.getLogger("torch").setLevel(logging.WARNING)

    return logger

logger = setup_logger()


class BrainTissueInference:

    def __init__(self,
                 dataset_dir: str | Path,
                 segm_dir: str | Path,
                 model_path: Optional[Union[str, Path]] = "models/model.pt",
                 device: str | torch.device = "cpu"
                 ) -> None:
        """
        Initialize the brain tissue segmentation inference workflow.
        Sets up model, dataset paths, output directory, and loads pretrained weights.
        
        Args:
            dataset_dir: Path to the directory containing input T1 sequences.
            segm_dir: Directory where predicted segmentations will be saved.
            model_path: Path to pretrained model checkpoint (default 'models/model.pt').
            device: Device to run inference on (default 'cpu', use 'cuda' if available).
        """
        
        # Ensure deterministic behavior for reproducibility
        set_determinism(seed=123)
        
        # Path to input images
        self.dataset_dir = Path(dataset_dir)

        # Path to save segmentation outputs
        self.segm_dir = Path(segm_dir)
        Path(segm_dir).mkdir(parents=True, exist_ok=True)

        # Load path for pretrained model
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {self.model_path}")

        # Set device
        self.device = device if torch.cuda.is_available() else "cpu"

        # Initialize UNet model for 3D multi-class segmentation (8 classes including background)
        self.model = UNet(
            spatial_dims=3,
            in_channels=1,          # Input channels (T1)
            out_channels=8,          # 7 output classes + background
            channels=(16, 32, 64, 128, 256),  # Feature channels
            strides=(2, 2, 2, 2),    # Downsampling strides
            num_res_units=2,         # Residual units
            act='relu',
            norm='batch',
            dropout=0.2
        ).to(self.device)

        # Initialize SegResNet model for 3D multi-class segmentation (7 classes + background)
        #self.model = SegResNet(
            #spatial_dims=3,
            #in_channels=1,          # Input channels (T1)
            #out_channels=8,          # 7 output classes + background
            #init_filters=16,  
            #blocks_down=(1,2,2,4),  
            #blocks_up = (1,1,1),    
            #dropout_prob=0.2
        #).to(self.device)

        logger.info("Brain tissue segmentation model initialized...")
        logger.info(f"{summary(self.model)}")
    
    def create_datalist(self) -> List[Dict[str, str]]:
        """
        Prepare a datalist from the input dataset for inference.
        Verifies T1 images exist, then creates a list of dictionaries
        with paths to T1 sequences for each subject.
        
        Returns:
            datalist: List of dictionaries, each containing paths for t1 images.
        """
        
        # Get sorted lists of T1 images inside the dataset directory
        t1s = sorted(self.dataset_dir.glob('*.nii.gz'))
        
        # Raise error if t1 images are missing
        if not t1s:
            raise FileNotFoundError(f"No T1 images found in {self.dataset_dir}")
        
        # Create dictionary list with string paths
        data_dict = [
            {'image': str(t1)} for t1 in t1s
        ]

        # Create datalist from dictionary
        datalist = [data_dict[i] for i in range(len(data_dict))]

        return datalist


    def infer(self, 
              batch_size: int = 1) -> None:
        """
        Run inference using the pretrained segmentation model on the input dataset.
        Sets up preprocessing, dataloader, inferer, postprocessing, and checkpoint loading.
        
        Args:
            batch_size: Mini-batch size for inference (default 1).
        """
        
        logger.info("Building inference pipeline...") 

        # Generate dataset list
        datalist = self.create_datalist()
        
        # Compose preprocessing pipeline for inference
        preprocessing = Compose([
            LoadImaged(keys=["image"], image_only=False),
            EnsureChannelFirstd(keys=["image"]),
            Orientationd(keys=["image", "label"], axcodes="RAS", labels=None),
            Resized(keys=["image"],spatial_size=(192,192,96),mode=("bilinear")),
            #Spacingd(keys=["image", "label"],pixdim=(1.0,1.0,1.0),mode=("bilinear", "nearest")),
            NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
        ])

        # Compose postprocessing pipeline for predictions
        postprocessing = Compose(
        [
            Activationsd(keys=["pred"], softmax=True), # Apply softmax to get probabilities for each class
            Invertd(
                keys=["pred"],
                transform=preprocessing,
                orig_keys="image",
                meta_keys="pred_meta_dict",
                meta_key_postfix="meta_dict",
                nearest_interp=False,
                to_tensor=True,
            ),
            AsDiscreted(keys=["pred"], argmax=True),
            #KeepLargestConnectedComponentd(keys=["pred"], connectivity=3),
            SaveImaged(keys="pred",
                       meta_keys="pred_meta_dict",
                       output_dir=self.segm_dir ,
                       output_ext=".nii.gz",
                       output_dtype="uint8",
                       output_postfix="seg", 
                       separate_folder=True,
                       ), 
        ]
        )

        # Create dataset and dataloader
        dataset = Dataset(data=datalist, transform=preprocessing)

        logger.info(f"Inference Dataset | {len(dataset)} images")

        dataloader = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0, 
            pin_memory = torch.cuda.is_available()
        )
        
        # Set up inferer for evaluation
        inferer = SimpleInferer()

        # Setup evaluator engine
        evaluator = SupervisedEvaluator(
            device=self.device,
            val_data_loader=dataloader,
            network=self.model,
            inferer=inferer,
            postprocessing=postprocessing,
            val_handlers=[StatsHandler(iteration_log=False)],  # Track metrics
            amp=True if torch.cuda.is_available() else False
        )
        
        # Load model checkpoint before evaluation
        checkpoint_loader = CheckpointLoader(load_path=self.model_path, load_dict={"model": self.model})
        checkpoint_loader.attach(evaluator) 
        
        logger.info(
            f"Config | device={self.device} | batch_size={batch_size}"
        )

        # Start inference
        try:
            logger.info("Inference started")
            evaluator.run()
            logger.info("Inference completed successfully")
        except Exception:
            logger.exception("Inference crashed")
            raise  # Ensure exceptions propagate


    def write_segmentation_csv(self, json_path):
        """Write segmentation statistics to CSV files for each subject using the predicted segmentations.
        Args:json_path: Path to the JSON file containing brain labeling schema.
                    {
                "0": "background",
                "1": "CSF",
                "2": "Cortical",
                "3": "Cerebrum WM",
                "4": "Subcortical GM",
                "5": "Cerebellum GM",
                "6": "Cerebellum WM",
                "7": "Brain-Stem"
            }
        """

        # Create datalist to get paths for all input images
        datalist = self.create_datalist()

        # Extract only the image paths from the datalist
        datalist = [item["image"] for item in datalist]

        for file_path in datalist:
            logger.info(f"Writing segmentation stats from {file_path}")

            element_path = Path(file_path)
            filename = element_path.name
            foldername = element_path.stem.replace('.nii', '')  # stem removes the suffix
                
            img_path = str(self.dataset_dir / filename)
            segm_path = str(self.segm_dir / foldername / filename.replace('.nii', '_seg.nii'))
            csv_path = str(self.segm_dir / foldername / filename.replace('.nii.gz', '.csv'))
            
            # Use get_stats function to extract statistics and write to CSV
            get_stats(img_path=img_path, segm_img_path=segm_path, json_path=json_path, output_path=csv_path)
        
        logger.info("Writing completed!")  





if __name__ == '__main__':

    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="MONAI UNet inference for brain tissue segmentation"
    )

    parser.add_argument(
        "--dataset_dir",
        type=str,
        required=True,
        help="Dataset directory containing T1 images for inference"
    )

    parser.add_argument(
        "--segm_dir",
        type=str,
        default='./segm_dir',
        help="Output directory to save segmentations"
    )

    parser.add_argument(
        "--model_path",
        type=str,
        default='./models/model.pt',
        help="Path to trained model"
    )

    parser.add_argument(
        "--json_path",
        type=str,
        default='./models/labels.json',
        help="Path to load brain labeling schema (.json)"
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device to use"
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size (default: 1)"
    )

    args = parser.parse_args()
    
    # Initialize inference workflow with specified parameters
    workflow = BrainTissueInference(
        dataset_dir = args.dataset_dir,
        segm_dir = args.segm_dir,
        model_path=args.model_path,
        device = args.device,
    )

    # Run inference workflow with specified parameters
    workflow.infer(
        batch_size=args.batch_size
        )

    # Write segmentation statistics to CSV files for each subject using the predicted segmentations
    workflow.write_segmentation_csv(json_path=args.json_path)


        