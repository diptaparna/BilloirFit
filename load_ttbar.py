# from colliderml.core import load_tables, collect_tables

# cfg = {
#     "dataset_id": "CERN/ColliderML-Release-1",
#     "channels": "ttbar",
#     "pileup": "pu200",
#     "objects": ["particles", "tracker_hits", "calo_hits", "tracks"],
#     "split": "train",
#     "lazy": False,
#     "max_events": 10,
#     "data_dir": "/home/diptaparna/.cache/colliderml"
# }

# tables = load_tables(cfg)
# frames = collect_tables(tables)

# print(frames['tracks'].head())

from datasets import load_dataset
import h5py
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from tqdm import tqdm
from colliderml.polars import explode_particles

max_tracks = 1000
dataset_name = "tracks"
output_filename = "dataset_{}.h5"

particles_cols = ["event_id", "particle_id", "vx", "vy", "vz", "primary"]
tracks_cols = ["event_id", "majority_particle_id", "d0", "z0", "qop", "phi", "theta"]
final_cols = [
    "d0",
    "z0",
    "qop",
    "phi",
    "theta",
    "vx",
    "vy",
    "vz",
    "primary",
    "vertex_id",
    "valid",
]

structured_arrays = []
# Stream first 100 events (only fetches data as you iterate)
ds_tracks = load_dataset("CERN/ColliderML-Release-1", "ttbar_pu200_tracks", split="train", streaming=True)
ds_particles = load_dataset("CERN/ColliderML-Release-1", "ttbar_pu200_particles", split="train", streaming=True)
N = 1000
for i, tracks, particles in zip(range(N), ds_tracks, ds_particles):
    # if i % 100 == 0:
    #     structured_arrays = np.array(structured_arrays)        
    #     with h5py.File(output_filename.format(int(i/100)), "w") as hf:
    #         if dataset_name in hf:
    #             del hf[dataset_name]
    #         dset = hf.create_dataset(dataset_name, data=structured_arrays)
    # structured_arrays = []
    print(i)
    print(particles)
    df_particles = explode_particles(particles)
    df_tracks = explode_particles(tracks)
    # df_merged = df_tracks.merge(
    #     df_particles,
    #     how="inner",
    #     left_on="majority_particle_id",
    #     right_on="particle_id",
    # )
    # df_merged["vertex_id"] = -1
    # sec_mask = ~df_merged["primary"]
    # df_merged.loc[sec_mask, "vertex_id"] = (
    #     df_merged[sec_mask].groupby(["vx", "vy", "vz"]).ngroup()
    # )
    # df_merged["valid"] = True

    # rec = df_merged[final_cols].to_records(index=False)
    # if len(rec) >= max_tracks:
    #     event_arr = rec[:max_tracks]
    # else:
    #     event_arr = np.zeros(max_tracks, dtype=rec.dtype)
    #     event_arr["valid"] = False
    #     event_arr["vertex_id"] = -1
    #     event_arr[: len(rec)] = rec
    # structured_arrays.append(event_arr)
