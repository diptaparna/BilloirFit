#!/usr/bin/env python3
"""Calculate normalisation dictionary (norm_dict.yaml) from HDF5 dataset files.

Computes the mean and standard deviation for dataset variables across HDF5 files
(such as train_ds/*.h5), filtering by validity masks when available, and saves
the result in YAML format compatible with Salt and other ML frameworks.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
import yaml
from tqdm import tqdm


def parse_args(args: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate norm_dict (mean and std) for variables in HDF5 dataset files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-i",
        "--input",
        type=str,
        default="train_ds",
        help="Path to directory containing H5 files, a glob pattern, or a single H5 file.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default="norm_dict.yaml",
        help="Path to output YAML file.",
    )
    parser.add_argument(
        "-d",
        "--datasets",
        "--dataset-names",
        "--dataset-name",
        dest="datasets",
        nargs="*",
        default=None,
        help="Dataset name(s) inside HDF5 files to process. If not specified, all datasets present in the files are processed.",
    )
    parser.add_argument(
        "-v",
        "--variables",
        nargs="+",
        default=None,
        help="Specific variables to compute stats for. If not specified, all numeric variables in the datasets are used.",
    )
    parser.add_argument(
        "--mask-var",
        type=str,
        default="valid",
        help="Boolean mask field name in structured array to filter valid entries (e.g. 'valid').",
    )
    parser.add_argument(
        "--no-mask",
        action="store_true",
        help="Disable masking by validity field and compute stats on all elements.",
    )
    parser.add_argument(
        "-n",
        "--num-files",
        type=int,
        default=None,
        help="Maximum number of files to process.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress bar.",
    )
    return parser.parse_args(args)


def resolve_files(input_path_str: str, max_files: int | None = None) -> list[Path]:
    """Resolve input path or glob pattern into a sorted list of Path objects."""
    path = Path(input_path_str)
    if path.is_file():
        files = [path]
    elif path.is_dir():
        files = sorted(path.glob("*.h5"))
        if not files:
            files = sorted(path.glob("**/*.h5"))
    else:
        # Treat as glob pattern
        files = [Path(p) for p in sorted(glob.glob(input_path_str))]

    if not files:
        raise FileNotFoundError(
            f"No HDF5 files found matching input path: {input_path_str}"
        )

    if max_files is not None and max_files > 0:
        files = files[:max_files]

    return files


def update_chan_stats(
    n_a: int,
    mean_a: float,
    m2_a: float,
    n_b: int,
    mean_b: float,
    m2_b: float,
) -> tuple[int, float, float]:
    """Combine two sets of count, mean, and sum of squared differences (M2) using Chan's method."""
    if n_a == 0:
        return n_b, mean_b, m2_b
    if n_b == 0:
        return n_a, mean_a, m2_a

    n_total = n_a + n_b
    delta = mean_b - mean_a
    mean_total = mean_a + delta * (n_b / n_total)
    m2_total = m2_a + m2_b + (delta**2) * (n_a * n_b / n_total)
    return n_total, mean_total, m2_total


def compute_norm_dict(
    files: list[Path],
    dataset_names: Sequence[str] | str | None = None,
    variables: Sequence[str] | None = None,
    mask_var: str | None = "valid",
    quiet: bool = False,
    dataset_name: str | None = None,
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute mean and standard deviation for variables across HDF5 datasets and files.

    If `dataset_names` is not provided (or None), all datasets present across the HDF5
    files are discovered and processed.
    """
    # Backwards compatibility for single dataset_name argument
    if dataset_name is not None and dataset_names is None:
        dataset_names = [dataset_name]
    elif isinstance(dataset_names, str):
        dataset_names = [dataset_names]

    # Running statistics per dataset and variable: {dset_name: {var: (count, mean, M2)}}
    stats: dict[str, dict[str, tuple[int, float, float]]] = {}
    dset_variables: dict[str, list[str]] = {}

    file_iterator = tqdm(files, desc="Processing HDF5 files", disable=quiet)

    for file_path in file_iterator:
        with h5py.File(file_path, "r") as hf:
            if dataset_names is not None:
                current_dsets = [d for d in dataset_names if d in hf]
            else:
                current_dsets = [
                    k for k in hf.keys() if isinstance(hf[k], h5py.Dataset)
                ]

            for dset in current_dsets:
                h5_dset = hf[dset]
                data = h5_dset[:]

                if data.dtype.names:
                    # Structured array / compound dtype
                    if mask_var and mask_var != "none" and mask_var in data.dtype.names:
                        mask = data[mask_var].astype(bool)
                        data_filtered = data[mask]
                    else:
                        data_filtered = data

                    if len(data_filtered) == 0:
                        continue

                    # Determine target variables for this dataset
                    if dset not in dset_variables:
                        if variables is not None:
                            target_vars = [
                                v for v in variables if v in data_filtered.dtype.names
                            ]
                        else:
                            target_vars = [
                                col
                                for col in data_filtered.dtype.names
                                if np.issubdtype(data_filtered.dtype[col], np.number)
                                or np.issubdtype(data_filtered.dtype[col], np.bool_)
                            ]
                        dset_variables[dset] = target_vars
                    else:
                        target_vars = dset_variables[dset]

                    if dset not in stats:
                        stats[dset] = {}

                    for var in target_vars:
                        if var not in data_filtered.dtype.names:
                            continue

                        vals = data_filtered[var].astype(np.float64)
                        finite_mask = np.isfinite(vals)
                        finite_vals = vals[finite_mask]

                        n_b = len(finite_vals)
                        if n_b == 0:
                            continue

                        mean_b = float(np.mean(finite_vals))
                        m2_b = float(np.sum((finite_vals - mean_b) ** 2))

                        if var not in stats[dset]:
                            stats[dset][var] = (n_b, mean_b, m2_b)
                        else:
                            n_a, mean_a, m2_a = stats[dset][var]
                            stats[dset][var] = update_chan_stats(
                                n_a, mean_a, m2_a, n_b, mean_b, m2_b
                            )
                else:
                    # Unstructured dataset (e.g. 1D or 2D array of numbers)
                    if np.issubdtype(data.dtype, np.number) or np.issubdtype(
                        data.dtype, np.bool_
                    ):
                        vals = data.astype(np.float64).ravel()
                        finite_mask = np.isfinite(vals)
                        finite_vals = vals[finite_mask]

                        n_b = len(finite_vals)
                        if n_b == 0:
                            continue

                        mean_b = float(np.mean(finite_vals))
                        m2_b = float(np.sum((finite_vals - mean_b) ** 2))

                        if dset not in stats:
                            stats[dset] = {}
                        if dset not in dset_variables:
                            dset_variables[dset] = [dset]

                        if dset not in stats[dset]:
                            stats[dset][dset] = (n_b, mean_b, m2_b)
                        else:
                            n_a, mean_a, m2_a = stats[dset][dset]
                            stats[dset][dset] = update_chan_stats(
                                n_a, mean_a, m2_a, n_b, mean_b, m2_b
                            )

    norm_dict: dict[str, dict[str, dict[str, float]]] = {}

    for dset, vars_dict in stats.items():
        norm_dict[dset] = {}
        for var, (count, mean, m2) in vars_dict.items():
            variance = m2 / count if count > 0 else 0.0
            std = float(np.sqrt(variance))
            norm_dict[dset][var] = {
                "mean": float(mean),
                "std": float(std),
            }

    if dataset_names is not None:
        for dset in dataset_names:
            if dset not in norm_dict:
                print(f"Warning: Dataset '{dset}' not found in any processed files.")

    for dset, target_vars in dset_variables.items():
        for var in target_vars:
            if dset in norm_dict and var not in norm_dict[dset]:
                print(
                    f"Warning: No valid data found for variable '{var}' in dataset '{dset}'"
                )

    return norm_dict


def main(args: Sequence[str] | None = None) -> None:
    parsed_args = parse_args(args)
    mask_var = None if parsed_args.no_mask else parsed_args.mask_var

    files = resolve_files(parsed_args.input, parsed_args.num_files)
    print(f"Found {len(files)} file(s) to process from: {parsed_args.input}")

    norm_dict = compute_norm_dict(
        files=files,
        dataset_names=parsed_args.datasets,
        variables=parsed_args.variables,
        mask_var=mask_var,
        quiet=parsed_args.quiet,
    )

    output_path = Path(parsed_args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        yaml.dump(norm_dict, f, sort_keys=False)

    print(f"\nSuccessfully wrote normalization dictionary to {output_path}:")
    print(yaml.dump(norm_dict, sort_keys=False))


if __name__ == "__main__":
    main()
