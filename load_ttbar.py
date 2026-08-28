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

# Stream first 100 events (only fetches data as you iterate)
ds = load_dataset("CERN/ColliderML-Release-1", "ttbar_pu200_particles", split="train", streaming=True)
for i, particles in enumerate(ds):
    if i >= 1:
        break
    print(particles['event_id'], particles['px'][0])
