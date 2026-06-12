import glob
import os
import torch
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Resized,
    NormalizeIntensityd,
    EnsureTyped,
    Activationsd,
    Invertd,
    AsDiscreted,
    SaveImaged,
    KeepLargestConnectedComponentd,
    FillHolesd
)
from monai.networks.nets import UNet
from monai.data import Dataset, DataLoader, decollate_batch
from monai.inferers import SimpleInferer
#from registration import perform_mni_registration
from extract_tissue_stats import get_stats


def infer_tissues(root_dir, dataset_dir, output_dir):
    # Paths and device setup
    datalist = sorted(glob.glob(os.path.join(dataset_dir, "*.nii.gz")))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Preprocessing pipeline
    preprocessing = Compose([
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),
            Resized(
                keys=["image"],
                spatial_size=(256,256,96),
                mode=("trilinear")  # Preserve label integers
            ),
            NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
            EnsureTyped(keys=["image"])
        ])

    # Dataset and DataLoader
    dataset = Dataset(data=[{"image": i} for i in datalist], transform=preprocessing)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4)

    # Inferer setup: sliding window inference
    inferer = SimpleInferer()

    # Postprocessing pipeline
    postprocessing = Compose(
        [
            Activationsd(keys=["pred"], softmax=True),
            Invertd(
                keys=["pred"],
                transform=preprocessing,
                orig_keys=["image"],
                meta_key_postfix="meta_dict",
                nearest_interp=False,
                to_tensor=True,
            ),
            AsDiscreted(keys=["pred"], argmax=True),
            #FillHolesd(keys=["pred"],connectivity=3),
            KeepLargestConnectedComponentd(keys=["pred"], connectivity=3), #Quita componentes no conectados
            #DilateMaskd(keys=["pred"], iterations=2, kernel_size=3), # iterations=1, kernel_size=3 (original)
            SaveImaged(keys=["pred"], meta_keys=["pred_meta_dict"], output_dir=output_dir), 
        ]
    )

    model = UNet(
            spatial_dims=3,
            in_channels=1,          # Input channels (T1)
            out_channels=8,          # 8 output classes + background
            channels=(16, 32, 64, 128, 256),  # Feature channels
            strides=(2, 2, 2, 2),    # Downsampling strides
            num_res_units=2,         # Residual units
            act='relu',
            norm='batch',
            dropout=0.2
        ).to(device)

    checkpoint = os.path.join(root_dir, "models", "best_model_081525.pt")
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()

    with torch.no_grad():
        for d in dataloader:
            images = d["image"].to(device)
            d["pred"] = inferer(inputs=images, network=model)
            # decollate the batch data into a list of dictionaries, then execute postprocessing transforms
            d = [postprocessing(i) for i in decollate_batch(d)]


    for element in datalist:
        filename = os.path.basename(element)
        foldername = os.path.splitext(filename)[0].replace('.nii', '')

        img_path = os.path.join(dataset_dir, filename)
        segm_path = os.path.join(output_dir, foldername, filename.replace('.nii', '_trans.nii'))
        json_path = os.path.join(root_dir, 'models', 'labels.json') #labels.json para etiquetas (background,GM,WM,CSF,DGM,CWM,CGM,Brainstem)
        csv_path = segm_path.replace('.nii.gz', '.csv')

        stats_df = get_stats(img_path=img_path,segm_img_path=segm_path, json_path=json_path,output_path=csv_path)
        #qa_df = extract_snr(orig_path=os.path.join(orig_dir, filename), stats_df=stats_df, qa_csv=segm_path.replace('.nii.gz', '_qa.csv'))


if __name__ == '__main__':

    root_dir = 'D:\\MONAI\\brain_imaging_cneuro\\Brain_Tissue_Segmentation\\'
    dataset_dir = "D:\\MONAI\\brain_imaging_cneuro\\Brain_Tissue_Segmentation\\test_data\\"
    output_dir = "D:\\MONAI\\brain_imaging_cneuro\\Brain_Tissue_Segmentation\\seg\\"
    infer_tissues(root_dir=root_dir, dataset_dir=dataset_dir, output_dir=output_dir)

    