import argparse
import h5py
import numpy as np
import polars as pl
from tqdm import tqdm
from colliderml.polars import explode_particles


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert ColliderML particles and tracks parquet files into an HDF5 dataset."
    )
    parser.add_argument(
        "-p",
        "--particles",
        type=str,
        default="/home/diptaparna/.cache/colliderml/CERN__ColliderML-Release-1/ttbar_pu200_particles/data/ttbar_pu200_particles/train-00000-of-01000.parquet",
        help="Path to the particles parquet file",
    )
    parser.add_argument(
        "-t",
        "--tracks",
        type=str,
        default="/home/diptaparna/.cache/colliderml/CERN__ColliderML-Release-1/ttbar_pu200_tracks/data/ttbar_pu200_tracks/train-00000-of-01000.parquet",
        help="Path to the tracks parquet file",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default="dataset.h5",
        help="Path to the output HDF5 file (default: dataset.h5)",
    )
    parser.add_argument(
        "--max-tracks",
        type=int,
        default=2000,
        help="Maximum number of tracks per event (default: 2000)",
    )
    return parser.parse_args()


def make_dataset(
    particles_path: str,
    tracks_path: str,
    output_filename: str,
    max_tracks: int = 2000,
):
    particles_cols = ["event_id", "particle_id", "vx", "vy", "vz", "primary", "vertex_primary"]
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
        "sec_vertex_id",
        "valid",
    ]

    print(f"Reading particles from: {particles_path}")
    particles = pl.read_parquet(particles_path, columns=particles_cols)

    print(f"Reading tracks from: {tracks_path}")
    tracks = pl.read_parquet(tracks_path, columns=tracks_cols)

    assert len(particles) == len(tracks), (
        f"Mismatch in number of events: len(particles)={len(particles)} vs len(tracks)={len(tracks)}"
    )
    n_events = len(particles)
    print(f"Processing {n_events} events...")

    structured_arrays = []
    events_arrays = []
    for i in tqdm(range(n_events)):
        df_particles = explode_particles(particles[i])
        df_tracks_all = explode_particles(tracks[i])

        pileup = int(df_particles["vertex_primary"].max()) if len(df_particles) > 0 else 0
        ntracks = len(df_tracks_all)
        events_arrays.append((pileup, ntracks))

        df_tracks = df_tracks_all.head(max_tracks)
        df_merged = df_tracks.merge(
            df_particles,
            how="inner",
            left_on="majority_particle_id",
            right_on="particle_id",
        )
        df_merged["vertex_id"] = df_merged.groupby(["vx", "vy", "vz"]).ngroup()
        df_merged["sec_vertex_id"] = -1
        sec_mask = ~df_merged["primary"]
        df_merged.loc[sec_mask, "sec_vertex_id"] = (
            df_merged[sec_mask].groupby(["vx", "vy", "vz"]).ngroup()
        )
        df_merged["primary"] = df_merged["primary"].astype(int)
        df_merged["valid"] = True

        rec = df_merged[final_cols].to_records(index=False)
        event_arr = np.zeros(max_tracks, dtype=rec.dtype)
        event_arr["valid"] = False
        event_arr["vertex_id"] = -1
        event_arr["sec_vertex_id"] = -1
        event_arr[: len(rec)] = rec
        structured_arrays.append(event_arr)

    structured_arrays = np.array(structured_arrays)
    events_arrays = np.array(
        events_arrays,
        dtype=[("pileup", "i8"), ("ntracks", "i8")],
    )

    print(f"Writing dataset to: {output_filename}")
    with h5py.File(output_filename, "w") as hf:
        if "tracks" in hf:
            del hf["tracks"]
        hf.create_dataset("tracks", data=structured_arrays)
        if "events" in hf:
            del hf["events"]
        hf.create_dataset("events", data=events_arrays)
    print("Done.")


def main():
    args = parse_args()
    make_dataset(
        particles_path=args.particles,
        tracks_path=args.tracks,
        output_filename=args.output,
        max_tracks=args.max_tracks,
    )


if __name__ == "__main__":
    main()
