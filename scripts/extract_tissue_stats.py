from ants import label_stats, image_read
import ants
import json
import pandas as pd

def get_stats(img_path, segm_img_path, json_path, output_path=None):
    with open(json_path, 'r') as f:
        labels_dict = json.load(f)
    #Create a new json using labels and classification of tissue 
    # Convert to DataFrame
    json_df = pd.DataFrame([
        {"LabelValue": int(key), "Name": value} 
        for key, value in labels_dict.items()
    ])
    #json_df = pd.DataFrame(labels_dict.items(), columns=['LabelValue', 'Name']).astype({'LabelValue': 'float64'})

    img = image_read(img_path)

    if img.dimension == 4:
        img = ants.slice_image(img, axis=3, idx=1)

    segm_img = image_read(segm_img_path)

    stats_df = label_stats(img, segm_img)
    stats_df = pd.merge(json_df, stats_df, on='LabelValue')


    if output_path is not None:
        stats_df.to_csv(output_path, index=False)

    return stats_df