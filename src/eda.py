import os
import zipfile
import pandas as pd
from io import BytesIO

# Code for choosing the best recording in the dataset

ZIP_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "highD-dataset-v1.0.zip")

def read_csv_from_zip(zf, path):
    with zf.open(path) as f:
        return pd.read_csv(BytesIO(f.read()))

summary = []
with zipfile.ZipFile(ZIP_PATH) as zf:
    all_names = zf.namelist()
    meta_files = sorted(n for n in all_names if n.endswith("_recordingMeta.csv"))

    for meta_file in meta_files:
        rec_id = os.path.basename(meta_file).split("_")[0]
        rec_meta = read_csv_from_zip(zf, meta_file).iloc[0]
        tracks_meta = read_csv_from_zip(zf, f"data/{rec_id}_tracksMeta.csv")

        n_lanes_upper = len(str(rec_meta["upperLaneMarkings"]).split(";")) - 1
        n_lanes_lower = len(str(rec_meta["lowerLaneMarkings"]).split(";")) - 1

        summary.append({
            "rec_id": rec_id,
            "locationId": rec_meta["locationId"],
            "lanes": f"{n_lanes_upper}+{n_lanes_lower}",
            "numVehicles": rec_meta["numVehicles"],
            "laneChanges": (tracks_meta["numLaneChanges"] > 0).sum(),
            "lc_ratio_%": round(100 * (tracks_meta["numLaneChanges"] > 0).mean(), 1)
        })

df_summary = pd.DataFrame(summary)
print(df_summary.to_string(index=False))