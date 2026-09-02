import os
import pandas as pd
import awkward as ak
import numpy as np
import uproot
from tqdm import tqdm
from billoir_exact import billoir_vertex_fit_batch


track_columns = [
    "t_*",
    "eLOC0_fit",
    "eLOC1_fit",
    "ePHI_fit",
    "eTHETA_fit",
    "eQOP_fit",
    "eT_fit",
    "cov_*",
    "vertex_id",
    "vertex_track_multiplicity",
]

edge_columns = [
    "true2t",
    "prompt",
    "vChi2",
    "vM",
    "vX",
    "vY",
    "vZ",
    "vR",
    "vRtrue",
    "vPt",
    "vPhi",
    "vEta",
    "vSigR",
    "vDZ",
    "vOpen2t",
]

columns = track_columns + edge_columns + ["itrk", "jtrk"]
track_keys = ["eLOC0", "eLOC1", "eQOP", "ePHI", "eTHETA"]


def process_event(event):
    itrk = ak.to_numpy(event.itrk)
    jtrk = ak.to_numpy(event.jtrk)
    M = len(itrk)
    if M == 0:
        return np.empty((0, 12), dtype=np.float64)

    d0 = ak.to_numpy(event.eLOC0_fit)
    z0 = ak.to_numpy(event.eLOC1_fit)
    qop = ak.to_numpy(event.eQOP_fit)
    phi = ak.to_numpy(event.ePHI_fit)
    theta = ak.to_numpy(event.eTHETA_fit)
    all_tracks = np.column_stack([d0, z0, qop, phi, theta])

    all_cov = np.empty((len(d0), 5, 5), dtype=np.float64)
    for i1, k1 in enumerate(track_keys):
        for i2, k2 in enumerate(track_keys):
            all_cov[:, i1, i2] = ak.to_numpy(event[f"cov_{k1}_{k2}"])

    track_params_batch = np.stack([all_tracks[itrk], all_tracks[jtrk]], axis=1)
    cov_matrices_batch = np.stack([all_cov[itrk], all_cov[jtrk]], axis=1)

    v_batch, v_cov_batch, track_p_batch, chi2_batch, ndf_batch = billoir_vertex_fit_batch(
        track_params_batch, cov_matrices_batch, max_iter=10
    )

    t_vx = ak.to_numpy(event.t_vx)
    t_vy = ak.to_numpy(event.t_vy)
    t_vz = ak.to_numpy(event.t_vz)

    true2t = ak.to_numpy(event.true2t)
    true_vx = (t_vx[itrk] + t_vx[jtrk]) * 0.5
    true_vy = (t_vy[itrk] + t_vy[jtrk]) * 0.5
    true_vz = (t_vz[itrk] + t_vz[jtrk]) * 0.5
    vadim_vx = ak.to_numpy(event.vX)
    vadim_vy = ak.to_numpy(event.vY)
    vadim_vz = ak.to_numpy(event.vZ)
    vadim_chi2 = ak.to_numpy(event.vChi2)

    return np.column_stack([
        true2t,
        true_vx,
        true_vy,
        true_vz,
        vadim_vx,
        vadim_vy,
        vadim_vz,
        v_batch[:, 0],
        v_batch[:, 1],
        v_batch[:, 2],
        vadim_chi2,
        chi2_batch,
    ])


if __name__ == "__main__":
    print("Loading ROOT dataset...")
    arr = uproot.concatenate(
        "/mnt/data/VrtGraphData.root:tracks", filter_name=columns, entry_stop=100
    )

    print(f"Fitting candidate vertices across {len(arr)} events using billoir_vertex_fit_batch...")
    results = [process_event(event) for event in tqdm(arr, desc="Processing events")]
    data = np.vstack([res for res in results if len(res) > 0])

    df = pd.DataFrame(
        data=data,
        columns=[
            "true2t",
            "t_vx",
            "t_vy",
            "t_vz",
            "vadim_vx",
            "vadim_vy",
            "vadim_vz",
            "dipta_vx",
            "dipta_vy",
            "dipta_vz",
            "vadim_chi2",
            "dipta_chi2",
        ],
    )

    output_file = "billoir_comparison_exact.h5"
    print(f"Saving {len(df):,} vertices to {output_file}...")
    df.to_hdf(output_file, key="vertices")
    print("Done!")


