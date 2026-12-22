"""Compute, plot, and export R1, S0, and ADC radiomics."""

import json
import logging
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import numpyradiomics as npr
import pandas as pd
from vreg.mod_affine import affine_reslice


_REGIONS = (
    "Healthy Tissue",
    "Tumour",
    "small_bowel",
    "duodenum",
    "colon",
    "urinary_bladder",
    "prostate",
    "Lymph Nodes",
)
_MAPS = ("R1", "S0", "ADC")
_MAP_LABELS = {
    "R1": ("R1 (/s)", "red", 10),
    "S0": ("S0 (Arbitrary Units)", "gold", 18000),
    "ADC": ("ADC (mm^2/s)", "blue", None),
}


def _safe_name(value):
    return re.sub(r'[<>:"/\\|?*]+', "_", str(value))


def _aligned_mask(mask_vol, reference_vol, mask_name):
    mask = np.asarray(mask_vol.values)
    reference = np.asarray(reference_vol.values)
    if mask.ndim != 3:
        raise ValueError(f"Mask {mask_name!r} must be 3D, got shape {mask.shape}.")
    if reference.ndim != 3:
        raise ValueError(
            f"Reference image must be 3D, got shape {reference.shape}."
        )

    if mask.shape == reference.shape and np.allclose(
        mask_vol.affine, reference_vol.affine
    ):
        return mask > 0

    aligned, affine = affine_reslice(
        mask,
        mask_vol.affine,
        reference_vol.affine,
        output_shape=reference.shape,
        order=0,
    )
    if aligned.shape != reference.shape or not np.allclose(
        affine, reference_vol.affine
    ):
        raise ValueError(
            f"Could not align mask {mask_name!r} to the R1 reference."
        )
    return aligned > 0


def _finite_number(value):
    number = float(value)
    return number if np.isfinite(number) else None


def calculate_radiomics(
    r1_vol,
    s0_vol,
    adc_vol,
    region_masks,
    output_dir,
    study_name,
):
    """Calculate first-order and GLCM features for each map and mask.

    JSON stores the feature values; a paired NPZ stores masked voxel values
    for the stage-14 histograms.
    """
    r1 = np.asarray(r1_vol.values, dtype=float)
    s0 = np.asarray(s0_vol.values, dtype=float)
    if r1.ndim != 3 or s0.ndim != 3:
        raise ValueError("R1 and S0 volumes must be three-dimensional.")
    if r1.shape != s0.shape or not np.allclose(r1_vol.affine, s0_vol.affine):
        raise ValueError("R1 and S0 volumes must share shape and affine.")

    adc_aligned = adc_vol.slice_like(r1_vol)
    adc = np.asarray(adc_aligned.values, dtype=float)
    if adc.shape != r1.shape or not np.allclose(
        adc_aligned.affine, r1_vol.affine
    ):
        raise ValueError("ADC could not be aligned to the R1 reference volume.")

    missing_regions = [name for name in _REGIONS if name not in region_masks]
    if missing_regions:
        raise ValueError(f"Missing masks for regions: {missing_regions}.")

    images = {"R1": r1, "S0": s0, "ADC": adc}
    feature_data = {}
    voxel_data = {}
    for region in _REGIONS:
        mask = _aligned_mask(region_masks[region], r1_vol, region)
        region_features = {}
        for map_name, image in images.items():
            valid_mask = mask & np.isfinite(image)
            if map_name == "ADC":
                valid_mask &= image > 0
            values = image[valid_mask]
            voxel_data[f"{_safe_name(region)}__{map_name}"] = values

            if values.size == 0:
                region_features[map_name] = {
                    "VoxelCount": 0,
                    "FirstOrder": {},
                    "GLCM": {},
                }
                continue

            first_order = npr.firstorder(
                image,
                valid_mask,
                voxelVolume=1,
                binWidth=5,
                voxelArrayShift=0,
                extend=True,
            )
            glcm_image = np.where(valid_mask, image, 0.0)
            glcm = npr.glcm(glcm_image, valid_mask, binCount=64)
            region_features[map_name] = {
                "VoxelCount": int(values.size),
                "FirstOrder": {
                    name: _finite_number(value)
                    for name, value in first_order.items()
                },
                "GLCM": {
                    name: _finite_number(value)
                    for name, value in glcm.items()
                },
            }
        feature_data[region] = region_features

    os.makedirs(output_dir, exist_ok=True)
    study_stem = _safe_name(study_name)
    json_path = os.path.join(output_dir, f"{study_stem}_radiomics.json")
    voxel_path = os.path.join(output_dir, f"{study_stem}_radiomics_voxels.npz")
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            {"study": str(study_name), "regions": feature_data},
            file,
            indent=2,
            allow_nan=False,
        )
    np.savez_compressed(voxel_path, **voxel_data)
    logging.info("Saved radiomics for %s to %s.", study_name, json_path)
    return json_path, voxel_path


def r1s0_hist(voxel_data_path, imagepath, study_name):
    """Create the per-region R1/S0/ADC histograms from stage-13 data."""
    os.makedirs(imagepath, exist_ok=True)
    with np.load(voxel_data_path, allow_pickle=False) as voxel_data:
        fig, axes = plt.subplots(
            len(_REGIONS),
            len(_MAPS),
            figsize=(18, 4 * len(_REGIONS)),
            squeeze=False,
        )
        fig.suptitle(f"R1, S0, and ADC radiomics: {study_name}")

        for row, region in enumerate(_REGIONS):
            for column, map_name in enumerate(_MAPS):
                ax = axes[row, column]
                values = np.asarray(
                    voxel_data[f"{_safe_name(region)}__{map_name}"],
                    dtype=float,
                )
                units, color, max_value = _MAP_LABELS[map_name]
                ax.set_title(f"{region} {map_name}")
                ax.set_xlabel(units)
                ax.set_ylabel("Voxels")

                if values.size == 0:
                    ax.text(
                        0.5,
                        0.5,
                        "No finite voxels",
                        transform=ax.transAxes,
                        ha="center",
                        va="center",
                    )
                    continue

                if max_value is None:
                    bins = np.histogram_bin_edges(values, bins=300)
                else:
                    lower_limit = min(0.0, float(np.min(values)))
                    bins = np.linspace(lower_limit, max_value, 301)
                ax.hist(values, bins=bins, color=color, alpha=0.75)
                stats_text = (
                    f"Mean = {np.mean(values):.2f}\n"
                    f"Median = {np.median(values):.2f}\n"
                    f"1 SD = {np.std(values):.2f}\n"
                    f"Bottom 5% = {np.percentile(values, 5):.2f}\n"
                    f"Bottom 10% = {np.percentile(values, 10):.2f}\n"
                    f"Top 10% = {np.percentile(values, 90):.2f}\n"
                    f"Top 5% = {np.percentile(values, 95):.2f}\n"
                    f"Volume = {values.size:,} Voxels"
                )
                ax.text(
                    0.98,
                    0.97,
                    stats_text,
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=8,
                    bbox={
                        "facecolor": "white",
                        "alpha": 0.85,
                        "boxstyle": "round",
                    },
                )
                if max_value is not None:
                    ax.set_xlim(right=max_value)

        fig.tight_layout()
        histogram_path = os.path.join(
            imagepath, f"{_safe_name(study_name)}_radiomics_histograms.png"
        )
        fig.savefig(histogram_path)
        plt.close(fig)
    logging.info("Saved radiomics histograms to %s.", histogram_path)
    return histogram_path


def export_radiomics_table(results_dir, csv_path):
    """Display and export a combined feature table for all saved studies."""
    if isinstance(results_dir, (str, os.PathLike)):
        results_dirs = [results_dir]
    else:
        results_dirs = list(results_dir)

    result_paths = sorted(
        os.path.join(directory, name)
        for directory in results_dirs
        for name in os.listdir(directory)
        if name.endswith("_radiomics.json")
    )
    if not result_paths:
        raise FileNotFoundError(
            "No radiomics result JSON files found in "
            f"{', '.join(map(os.fspath, results_dirs))}."
        )

    rows = []
    for result_path in result_paths:
        with open(result_path, encoding="utf-8") as file:
            result = json.load(file)
        for region, map_features in result["regions"].items():
            for map_name, features in map_features.items():
                row = {
                    "Study": result["study"],
                    "Region": region,
                    "Map": map_name,
                    "VoxelCount": features["VoxelCount"],
                }
                row.update(
                    {
                        f"FirstOrder_{name}": value
                        for name, value in features["FirstOrder"].items()
                    }
                )
                row.update(
                    {
                        f"GLCM_{name}": value
                        for name, value in features["GLCM"].items()
                    }
                )
                rows.append(row)

    table = pd.DataFrame(rows)
    leading_columns = ["Study", "Region", "Map", "VoxelCount"]
    feature_columns = sorted(
        column for column in table.columns if column not in leading_columns
    )
    table = table.reindex(columns=leading_columns + feature_columns)
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    table.to_csv(csv_path, index=False)
    print(table.to_string(index=False))
    logging.info("Saved combined radiomics table to %s.", csv_path)
    return table
