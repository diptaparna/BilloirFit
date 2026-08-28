import fnmatch
import pandas as pd
import awkward as ak
import numpy as np
import uproot
from tqdm import tqdm
from billoir_reduced_new import billoir_vertex_fit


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

arr = uproot.concatenate(
    "/mnt/data/VrtGraphData.root:tracks", filter_name=columns, entry_stop=20
)

track_keys = ["eLOC0", "eLOC1", "eQOP", "ePHI", "eTHETA"]
data = []
for event in tqdm(arr):
    df_vertices = ak.to_dataframe(event[edge_columns + ["itrk", "jtrk"]])
    for vertex in df_vertices.query("true2t==1").itertuples():
        itrk = vertex.itrk
        jtrk = vertex.jtrk

        d0 = event.eLOC0_fit[[itrk, jtrk]]
        z0 = event.eLOC1_fit[[itrk, jtrk]]
        qop = event.eQOP_fit[[itrk, jtrk]]
        phi = event.ePHI_fit[[itrk, jtrk]]
        theta = event.eTHETA_fit[[itrk, jtrk]]
        track_params = np.column_stack([d0, z0, qop, phi, theta])

        cov_matrices = np.array(
            [
                [[event[f"cov_{k1}_{k2}"][t] for k2 in track_keys] for k1 in track_keys]
                for t in [itrk, jtrk]
            ]
        )

        vtx, vtx_cov, track_p, chi2, ndf = billoir_vertex_fit(
            track_params, cov_matrices, [0, 0, 0], max_iter=10
        )

        vertex_info = (
            vertex.true2t,
            (event.t_vx[itrk] + event.t_vx[jtrk]) / 2,
            (event.t_vy[itrk] + event.t_vy[jtrk]) / 2,
            (event.t_vz[itrk] + event.t_vz[jtrk]) / 2,
            vertex.vX,
            vertex.vY,
            vertex.vZ,
            *vtx,
            vertex.vChi2,
            chi2,
        )
        data.append(vertex_info)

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

df.to_hdf('billoir_comparison.h5', key='vertices')
