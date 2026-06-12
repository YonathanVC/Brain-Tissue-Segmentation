import os
import json

dataroot = 'D:\\MONAI\\brain_imaging_cneuro\\Brain_Tissue_Segmentation\\cleaned_data\\'

test_dir = os.path.join(dataroot, "ImagesTs\\")
train_dir = os.path.join(dataroot, "ImagesTr\\")
label_dir = os.path.join(dataroot, "LabelsTr\\")


datalist_json = {"testing": [], "training": []}


datalist_json["testing"] = [
    {"image": os.path.join(test_dir, file)} for file in os.listdir(test_dir) if file.endswith(".nii.gz") 
]

datalist_json["training"] = [
    {
        "image": os.path.join(train_dir, file),
        "label": os.path.join(label_dir, label)
    }
    for file, label in zip(
        os.listdir(train_dir),
        os.listdir(label_dir)
    )
    if file.endswith(".nii.gz") 
    and label.endswith(".nii.gz") 
]
datalist_file = "dataset.json"

with open(datalist_file, "w", encoding="utf-8") as f:
    json.dump(datalist_json, f, ensure_ascii=False, indent=4)
print(f"Datalist is saved to {datalist_file}")