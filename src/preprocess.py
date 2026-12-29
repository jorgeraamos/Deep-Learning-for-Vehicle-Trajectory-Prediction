import os
import numpy as np
import pandas as pd
import torch

# Columns that contain the information of the neighbours of each vehicle
# Notice that it is recorded the vehicle which appears first in each column, no matter
# the distance, and if the value of the columns is 0 means that there is no neighbour in
# that direction
NEIGHBOR_COLS = [
    "precedingId",
    "followingId",
    "leftPrecedingId",
    "leftAlongsideId",
    "leftFollowingId",
    "rightPrecedingId",
    "rightAlongsideId",
    "rightFollowingId",
]

"""
 This function processes a 5hz recording and gives a dictionary of tensors ready for PyTorch:
    - target_hist:   (N, obs_len, 4) -> [x_rel, y_rel, vx, vy]
    - target_future: (N, pred_len, 2) -> [x_rel, y_rel] 
    - neighbors_hist:(N, max_neighbors, obs_len, 4) -> [dx, dy, dvx, dvy]
    - neighbor_mask: (N, max_neighbors) -> bool (True if the neighbour is valid)
    - is_lane_change:(N,) -> bool (True if it changes lane in pred_len)
    - last_vel:      (N, 2) -> [vx_t, vy_t] 
"""
def process_recording(
    rec_id: str, # id of the recording you want to process
    raw_dir: str = "data/raw", # rute of the data folder
    obs_len: int = 10, # 10 steps at 5hz --> 2s for observing the trajectory 
    pred_len: int = 15, # 15 step at 5hz --> 3s for predicting the future trajectory
    max_neighbors: int = 6, # saving as maximum 6 neighbours
    stride: int = 5, # how we advance in each window
):
    # We read the data, track and tracksMeta files, of the recording selected
    tracks = pd.read_csv(os.path.join(raw_dir, f"{rec_id}_tracks.csv")) 
    meta = pd.read_csv(os.path.join(raw_dir, f"{rec_id}_tracksMeta.csv"))

    # We add the field drivingDirection from the meta file to the track file (in order to rotate
    # the space when necessary)
    tracks = tracks.merge(meta[["id", "drivingDirection"]], on="id", how="left")

    # Downsampling from 25hz to 5hz ( Δt = 0.2s) in order to avoid irrelevant frames (we take every 5 frames)
    tracks = tracks[tracks["frame"] % 5 == 0].copy()
    # We sort from vehicle and time
    tracks.sort_values(["id", "frame"], inplace=True)

    # Normalizar sentido de marcha: todos avanzan hacia +x
    # Normalize the direction of travel so that all the vehicles of the dataset travel in the same direction
    dir1_mask = tracks["drivingDirection"] == 1
    for col in ["x", "y", "xVelocity", "yVelocity"]:
        tracks.loc[dir1_mask, col] *= -1.0


    # In order to make a more efficient search, we create a dictionary where the key is the id 
    # of the vehicle and the value is a dictonary that contains all the sorted data of that vehicle saved in arrays.
    veh_data = {}
    for vid, df_v in tracks.groupby("id"):
        frames = df_v["frame"].to_numpy()
        states = df_v[["x", "y", "xVelocity", "yVelocity"]].to_numpy(dtype=np.float32)
        lanes = df_v["laneId"].to_numpy()
        neigh_ids = df_v[NEIGHBOR_COLS].to_numpy(dtype=np.int64)
        frame_to_idx = {f: i for i, f in enumerate(frames)}
        veh_data[vid] = {
            "frames": frames,
            "states": states,
            "lanes": lanes,
            "neigh_ids": neigh_ids,
            "f2i": frame_to_idx,
        }

    target_hist_list = []
    target_fut_list = []
    neigh_hist_list = []
    neigh_mask_list = []
    lc_label_list = []
    last_vel_list = []

    # We will look over 25 frames (10 for the observing and 15 for the future prediction)
    total_len = obs_len + pred_len

    for vid, data in veh_data.items():
        frames = data["frames"]
        states = data["states"]
        lanes = data["lanes"]
        neigh_ids = data["neigh_ids"]
        n_frames = len(frames)

        # If that vehicle doesn't have enough frames we discard it
        if n_frames < total_len:
            continue

        for start in range(0, n_frames - total_len + 1, stride):
            # We define the start, the actual moment and the end of each index
            t_idx = start + obs_len - 1
            end_idx = start + total_len

            # We verify that each step is of 5 frames
            if frames[end_idx - 1] - frames[start] != (total_len - 1) * 5:
                continue

            hist_states = states[start : t_idx + 1].copy()  # states before the actual state    
            fut_states = states[t_idx + 1 : end_idx, :2].copy()  # future states
            fut_lanes = lanes[t_idx : end_idx]  # futures lanes

            # We take (x_t, y_t) as the center in the isntant t
            origin = hist_states[-1, :2].copy()
            # Pace at the actual moment t
            vel_t = hist_states[-1, 2:4].copy()

            # We subtract the value of the origin to the past and future positions to see how the 
            # vehicle has moved and will move
            hist_states[:, :2] -= origin
            fut_states -= origin

            # Label of the maneuver, it indicates if the laneId will change in the next 3s
            is_lc = bool(np.any(fut_lanes != fut_lanes[0]))

            # Extraer vecinos activos en el instante t
            # Take the active neighbours in the instant t
            candidate_ids = [nid for nid in neigh_ids[t_idx] if nid > 0 and nid in veh_data]
            # Eliminate the possible duplicates
            candidate_ids = list(dict.fromkeys(candidate_ids))

            obs_frames = frames[start : t_idx + 1]
            valid_neighbors = []

            for nid in candidate_ids:
                ndata = veh_data[nid]
                nf2i = ndata["f2i"]
                # Comprobar si el vecino existe en los 10 frames de observación
                # Check if the neighbour has been in the 10 frames of the observation
                # If that is the case, we take its trajectory and pass its coordinates and pace
                # relatively to the objective vehicle
                if all(f in nf2i for f in obs_frames):
                    n_idxs = [nf2i[f] for f in obs_frames]
                    n_states = ndata["states"][n_idxs].copy()  # (10, 4)
                    # coordinates and pace relatively to the objective vehicle
                    n_states[:, :2] -= origin
                    n_states[:, 2:4] -= vel_t
                    dist_t = np.linalg.norm(n_states[-1, :2])
                    valid_neighbors.append((dist_t, n_states))

            # Ordenar vecinos por distancia en el instante t y quedarse con max_neighbors
            # Sort neighbor by distance in the instant t
            valid_neighbors.sort(key=lambda item: item[0])
            # We take the max neighbors
            valid_neighbors = valid_neighbors[:max_neighbors]

            # Creates a matrix up to 6 neighbours with the obs_len and 4 relative variables (dx,dy,dvx,dvy)
            n_tensor = np.zeros((max_neighbors, obs_len, 4), dtype=np.float32)
            # Indicates which of the six neighbours positions are active
            n_mask = np.zeros((max_neighbors,), dtype=bool)

            for k, (_, n_st) in enumerate(valid_neighbors):
                n_tensor[k] = n_st
                n_mask[k] = True

            target_hist_list.append(hist_states)
            target_fut_list.append(fut_states)
            neigh_hist_list.append(n_tensor)
            neigh_mask_list.append(n_mask)
            lc_label_list.append(is_lc)
            last_vel_list.append(vel_t)

    #Finally we return a dictionary with all the information:
    return {
        "target_hist": torch.tensor(np.array(target_hist_list)),
        "target_future": torch.tensor(np.array(target_fut_list)),
        "neighbors_hist": torch.tensor(np.array(neigh_hist_list)),
        "neighbor_mask": torch.tensor(np.array(neigh_mask_list)),
        "is_lane_change": torch.tensor(np.array(lc_label_list)),
        "last_vel": torch.tensor(np.array(last_vel_list)),
    }


# Function for building the splits
def build_splits(raw_dir="data/raw", out_dir="data/processed"):
    os.makedirs(out_dir, exist_ok=True)
    splits = {
        "train": ["01"],
        "val": ["15"],
        "test": ["25"],
    }

    for split_name, rec_ids in splits.items():
        merged = None
        for rid in rec_ids:
            print(f"[{split_name}] Processing recording {rid}...")
            data = process_recording(rid, raw_dir=raw_dir)
            if merged is None:
                merged = data
            else:
                for k in merged:
                    merged[k] = torch.cat([merged[k], data[k]], dim=0)

        n_total = len(merged["target_hist"])
        n_lc = int(merged["is_lane_change"].sum().item())
        print(
            f"  -> Saved {split_name}.pt | Windows: {n_total} "
            f"(Lane-keeping: {n_total - n_lc}, Lane-change: {n_lc})"
        )
        torch.save(merged, os.path.join(out_dir, f"{split_name}.pt"))


if __name__ == "__main__":
    build_splits()