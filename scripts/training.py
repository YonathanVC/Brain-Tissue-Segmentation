# version 6/1/2025
from pathlib import Path
import sys
import logging
import argparse
from sklearn.model_selection import train_test_split
import torch
from typing import Dict, List, Optional, Tuple
from monai.losses import DiceCELoss  # Changed to multi-class loss
from monai.transforms import (
    Compose, NormalizeIntensityd, AsDiscreted, LoadImaged, EnsureChannelFirstd, RandBiasFieldd,Orientationd,
    Resized, RandSpatialCropd, RandFlipd, RandRotated, RandScaleIntensityd,RandAdjustContrastd,RandRotated,Rand3DElasticd,
    RandShiftIntensityd, EnsureTyped, Activationsd, EnsureTyped, KeepLargestConnectedComponentd,Spacingd
)
from monai.networks.nets import UNet, SegResNet

from monai.data import Dataset, DataLoader
from monai.engines import SupervisedTrainer, SupervisedEvaluator
from monai.handlers import (
    StatsHandler, EarlyStopHandler,TensorBoardStatsHandler, TensorBoardImageHandler,
    ValidationHandler, CheckpointSaver, CheckpointLoader,MeanDice,LrScheduleHandler
)
from ignite.metrics import Accuracy
from monai.handlers.utils import from_engine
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

    log_file = log_dir / "training.log"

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

class BrainTissueTraining: 
    
    def __init__(self,
    root_dir: str | Path,
    device: str | torch.device = "cpu"
    ) -> None:
        """
        Initialize the brain tissue segmentation training workflow.
        Sets up model, loss, optimizer, metrics, and output directories.
        
        Args:
            root_dir: Root directory containing the dataset and where outputs/checkpoints will be saved.
        """
        # Ensure deterministic behavior for reproducibility
        set_determinism(seed=123)

        # Path to root directory
        root_dir = Path(root_dir)

        # Helps speed up training if input size is constant
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False  
        
        # Path to dataset directory 
        self.dataset_dir = Path(root_dir)/'cleaned_data'

        # Path to save training outputs
        self.output_dir = root_dir / "results"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Path to save model checkpoints
        self.chkpt_dir = Path(root_dir)/'models'
        self.chkpt_dir.mkdir(parents=True, exist_ok=True)
        
        # Set device
        self.device = torch.device(device)
        if device != "cpu" and not torch.cuda.is_available():
            logger.warning("CUDA not available, using CPU")
            self.device = torch.device("cpu")
        
        # Initialize UNet model for 3D multi-class segmentation (7 classes + background)
        self.model = UNet(
            spatial_dims=3,
            in_channels=1,          # Input channels (T1)
            out_channels=8,          # 7 output classes + background
            channels=(16, 32, 64, 128, 256),  # Feature channels
            strides=(2, 2, 2, 2),    # Downsampling strides
            num_res_units=2,         # Residual units
            dropout=0.2,
        ).to(self.device)

        
        self.loss = DiceCELoss(softmax=True, to_onehot_y=True, batch=True, squared_pred=True)
                               #weight=fractions)
        # Initialize metrics for training and validation
        self.key_train_metric = Accuracy(output_transform=from_engine(["pred", "label"]))
        self.key_val_metric = MeanDice(include_background=False, output_transform=from_engine(["pred", "label"]))
        #self.additional_metric = Accuracy(output_transform=from_engine(["pred", "label"]))
        self.additional_metric = MeanDice(include_background=False, reduction=None, output_transform=from_engine(["pred", "label"]))

        # Optimizer: Adam with weight decay for regularization
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-4, weight_decay=1e-5)
        
        logger.info("Brain tissue segmentation model initialized...")
        logger.info(f"{summary(self.model)}")

    
    def create_datalist(
            self, val_size: float = 0.2
    ) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
        """
        Prepare train/validation datalist from the dataset.
        
        Args:
            val_size: Fraction of dataset to use for validation (default 0.2).
        
        Returns:
            train_datalist: List of dictionaries with paths for each training patient (t1).
            val_datalist: List of dictionaries with paths for each validation patient (t1).
        """

        # Gather image and label paths 
        image_dir = self.dataset_dir/'Images'
        label_dir = self.dataset_dir/'Corrected_Labels'
        
        # Get sorted lists of NIfTI files using pathlib
        images = sorted(image_dir.glob('*.nii.gz'))
        labels = sorted(label_dir.glob('*.nii.gz'))
        
        # Raise error if any modality is missing
        if not images:
            raise FileNotFoundError(f"No images found in {image_dir}")
        if not labels:
            raise FileNotFoundError(f"No labels found in {label_dir}")
        
        # Check for mismatched counts
        if len(images) != len(labels):
            raise ValueError(f"Mismatched files: {len(images)} images vs {len(labels)} labels")
        
        # Create dictionary for each subject containing paths to images and labels
        datalist = [
            {'image': str(img), 'label': str(lbl)} 
            for img, lbl in zip(images, labels)
        ]
        
        # Train/validation split
        indices = list(range(len(datalist)))
        train_idx, val_idx = train_test_split(
            indices,
            test_size=val_size,
            random_state=42,
            shuffle=True
            )

        # Create datalist from dictionary 
        train_data = [datalist[i] for i in train_idx]
        val_data = [datalist[i] for i in val_idx]
        
        return train_data,val_data    

    def train(self,
              checkpoint_path: Optional[str] = None,
              max_epochs: int = 150,
              batch_size: int = 2, 
              ) -> None:
        
        """
        Build and run the full training pipeline for brain tissue segmentation.
        Sets up preprocessing, data loaders, trainer/evaluator engines, metrics, checkpointing, and early stopping.
        
        Args:
            checkpoint_path: Optional path to load pretrained weights from a saved epoch(.pt).
            max_epochs: Maximum number of training epochs (default 100).
            batch_size: Mini-batch size for training (default 2).
        """
        
        logger.info("Building training pipeline...") 
        
        # Generate dataset list for training and validation
        train_datalist, val_datalist = self.create_datalist()

        # Compose preprocessing pipeline for training and validation

        # Deterministic transforms for both training and validation
        det_transforms = Compose([
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            Orientationd(keys=["image", "label"], axcodes="RAS", labels=None),
            Resized(keys=["image", "label"],spatial_size=(192,192,96),mode=("bilinear", "nearest")),
            #Spacingd(keys=["image", "label"],pixdim=(1.0,1.0,1.0),mode=("bilinear", "nearest")),
            NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
            #EnsureTyped(keys=["image", "label"])
        ])
        

        # Random transforms for training only
        rand_transforms = Compose([
                #RandSpatialCropd(keys=["image", "label"],roi_size=(96,96,96),random_size=False),
                #RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
                #RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
                #RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
                RandRotated(
                        keys=["image", "label"],
                        range_x=(-0.1, 0.1),    # ± ~6° en eje X
                        range_y=(-0.1, 0.1),    # ± ~6° en eje Y
                        range_z=(-0.1, 0.1),    # ± ~6° en eje Z
                        prob=0.3,
                        mode=("bilinear", "nearest"),   # bilinear para imagen, nearest para label
                        padding_mode="zeros",           # Rellenar con 0 fuera del FOV
                        keep_size=True,                   # Mantener spatial_size del patch
                    ),
                Rand3DElasticd(keys=["image", "label"],sigma_range=(3,5),magnitude_range=(50,100),prob=0.05, padding_mode="zeros", mode=("bilinear", "nearest")), 
                #RandScaleIntensityd(keys=["image"], factors=0.1, prob=1.0),
                #RandBiasFieldd(keys = ["image"], coeff_range = (0.0,0.1), prob=0.3),
                RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.3),
                RandAdjustContrastd(keys=["image"],gamma=(0.9,1.1),prob=0.3) 
        ])

        # Compose postprocessing pipeline for predictions
        post_transforms = Compose([
            Activationsd(keys="pred", softmax=True),  # Multi-class activation
            AsDiscreted(
                keys=["pred","label"], 
                argmax=[True,False],         # Convert to class indices
                to_onehot = 8         # for one-hot output
            ),
            #KeepLargestConnectedComponentd(keys="pred", connectivity=2)
        ])

        train_preprocessing = Compose([det_transforms, rand_transforms])
        val_preprocessing = Compose([det_transforms])

        # Create dataset and dataloader for training and validation
        train_dataset = Dataset(data=train_datalist, transform=train_preprocessing)
        val_dataset = Dataset(data=val_datalist, transform=val_preprocessing)

        logger.info(
                    f"Training Dataset = {len(train_dataset)} images | "
                    f"Validation Dataset = {len(val_dataset)} images | "
                )

        train_dataloader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=True
        )

        val_dataloader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=True,
        )

         # Inferers for training and validation
        train_inferer = SimpleInferer()
        val_inferer = SlidingWindowInferer(roi_size=(96,96,96), sw_batch_size=2, overlap=0.5, mode="gaussian", device=self.device)
        #val_inferer = SimpleInferer()

        
        # Learning rate scheduler
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=self.optimizer, T_max=max_epochs)
        
        # Set up evaluator engine for validation
        evaluator = SupervisedEvaluator(
        device=self.device,
        val_data_loader=val_dataloader,
        network=self.model,
        inferer=val_inferer,
        key_val_metric={"val_mean_dice":self.key_val_metric},
        additional_metrics={"val_acc":self.additional_metric},
        postprocessing=post_transforms,
        val_handlers= [
            StatsHandler(tag_name="val_loss",
                         iteration_log=False,
                         epoch_log=True, 
                         name='val_stats',
                         output_transform=lambda x: None),
            TensorBoardStatsHandler(log_dir=self.output_dir, 
                                    iteration_log=False,
                                    epoch_log=True,
                                    output_transform=lambda x: None,
                                    global_epoch_transform=lambda x: x.state.epoch),
            TensorBoardImageHandler(
            log_dir=self.output_dir,
            batch_transform=from_engine(["image", "label"]),
            output_transform=from_engine(["pred"]),
        ),
            CheckpointSaver(
                save_dir=self.chkpt_dir,
                save_dict={"model": self.model},
                save_key_metric=True,
                key_metric_filename="model.pt",
                )
            ] ,
        amp=True if torch.cuda.is_available() else False     
        )   
        
        # Set up trainer engine for training
        trainer = SupervisedTrainer(
        device=self.device,
        max_epochs=max_epochs,
        train_data_loader=train_dataloader,
        network=self.model,
        optimizer=self.optimizer,
        loss_function=self.loss,
        inferer=train_inferer,
        postprocessing=post_transforms,
        key_train_metric={"train_acc":self.key_train_metric},
        train_handlers = [
            ValidationHandler(validator=evaluator, epoch_level=True, interval=1),
            LrScheduleHandler(lr_scheduler=lr_scheduler, print_lr=True),
            # --- Iteration-level: logs train loss each iteration to console ---
            StatsHandler(
            name="train_log",
            tag_name="train_loss",
            iteration_log=True,
            epoch_log=False,
            output_transform=from_engine(['loss'], first=True)
            ),
            # --- Epoch-level: logs train_acc (and any other metrics) to console ---
            StatsHandler(
            name="train_metrics_log",
            iteration_log=False,
            epoch_log=True,
            output_transform=lambda x: None,  # metrics come from state.metrics
            ),
            # --- TensorBoard: iteration-level loss curve ---
            TensorBoardStatsHandler(
                log_dir=self.output_dir,
                tag_name="train_loss",
                iteration_log=True,
                epoch_log=False,
                output_transform=from_engine(['loss'], first=True)
            ),
            # --- TensorBoard: epoch-level metrics (train_acc + anything else) ---
            TensorBoardStatsHandler(
                log_dir=self.output_dir,
                iteration_log=False,
                epoch_log=True,
                output_transform=lambda x: None,
                global_epoch_transform=lambda x: x.state.epoch,
            ),
            #StatsHandler(name="train_log",tag_name="train_loss", output_transform=from_engine(['loss'], first=True)),
            #TensorBoardStatsHandler(log_dir=self.output_dir,tag_name="train_loss", output_transform=from_engine(['loss'], first=True))
        ],
        amp=True if torch.cuda.is_available() else False
        )
        
        # Set up early stopping based on validation mean dice score
        early_stopper = EarlyStopHandler(
            patience=50,
            score_function=lambda x: x.state.metrics["val_mean_dice"],
            epoch_level=True,
            trainer=trainer,
            min_delta=0.01, 
            cumulative_delta=True       
        )
        
        # Attach early stopper to the evaluator so it can monitor validation performance
        early_stopper.attach(evaluator)
        
        # Set up checkpoint saver to save model and training state every epoch
        checkpoint_saver = CheckpointSaver(
            save_dir=self.chkpt_dir,
            save_dict={
                "model": self.model,
                "optimizer": self.optimizer,
                "trainer": trainer,
                "scheduler": lr_scheduler 
            },
            save_interval=1,  # Save every epoch
            epoch_level=True,
            save_final=False,  
            save_key_metric=False,
            n_saved=1
        )
        
        # Attach checkpoint saver to the trainer so it can save checkpoints during training
        checkpoint_saver.attach(trainer)

        # If a checkpoint path is provided and exists, load the checkpoint to resume training        
        if checkpoint_path is not None and Path(checkpoint_path).exists():
            
            checkpoint_loader = CheckpointLoader(
            load_path=checkpoint_path,
            load_dict={
                "model": self.model,
                "optimizer": self.optimizer,
                "trainer": trainer,
                "scheduler": lr_scheduler 
            },
            map_location=self.device
            )
        
            # Attach checkpoint loader to the trainer to load the checkpoint before training starts
            checkpoint_loader.attach(trainer) 

        logger.info(
            f"Config | device={self.device} | "
            f"epochs={max_epochs} | "
            f"batch_size={batch_size} | "
            f"lr={self.optimizer.param_groups[0]['lr']}"
        )     

        # Start training
        try:
            logger.info("Training started")
            trainer.run()
            logger.info("Training completed successfully")
        except Exception:
            logger.exception("Training crashed")
            raise
 
        
if __name__=="__main__":

    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="MONAI UNet training for brain tissue segmentation"
    )

    parser.add_argument(
        "--root_dir",
        type=str,
        required=True,
        help="Root directory containing cleaned_data/, models/, and results/"
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device to use"
    )

    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=None,
        help="Optional path to load pretrained weights from a saved epoch(.pt)"
    )

    parser.add_argument(
        "--max_epochs",
        type=int,
        default=150,
        help="Number of training epochs (default: 200)"
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=2,
        help="Batch size (default: 2)"
    )

    args = parser.parse_args()

    # Initialize training workflow
    workflow = BrainTissueTraining(
        root_dir=args.root_dir,
        device=args.device,
    )

    # Run training workflow with specified parameters
    workflow.train(
        checkpoint_path=args.checkpoint_path,
        max_epochs=args.max_epochs,
        batch_size=args.batch_size
    )
    