"""Compute per-region R1, S0, and ADC radiomics."""

import logging
import os

import dbdicom as db

from miblab import pipe
from rectify.utils.radiomics import calculate_radiomics
from rectify.utils.segmentation import _TOTAL_MR_STRUCTURES


PIPELINE = "rectify"


def _study_name(series):
    parts = (
        part[0] if isinstance(part, tuple) else part
        for part in series[1:3]
    )
    return "_".join(str(part) for part in parts)


def run(build, logfile):
    dir_r1s0 = os.path.join(build, PIPELINE, "stage_07_r1s0_maps_whole")
    dir_adc = os.path.join(build, PIPELINE, "stage_03_describe_dce")
    dir_organs = os.path.join(build, PIPELINE, "stage_05_autosegment_organs")
    dir_tumour = os.path.join(build, PIPELINE, "stage_08_segment_tumourht")
    dir_lymph_nodes = os.path.join(
        build, PIPELINE, "stage_09_segment_lymphnodes"
    )
    dir_output = pipe.stage_output_dir(build, PIPELINE, __file__)
    input_dirs = (
        dir_r1s0,
        dir_adc,
        dir_organs,
        dir_tumour,
        dir_lymph_nodes,
    )
    for input_dir in input_dirs:
        if not os.path.exists(input_dir):
            raise FileNotFoundError(f"{input_dir} does not exist.")

    r1_series_list = db.series(dir_r1s0, desc="R1_vfa")
    if not r1_series_list:
        raise ValueError(f"No R1_vfa series found in {dir_r1s0}.")

    for r1_series in r1_series_list:
        study = r1_series[1:3]
        r1s0_maps = [dir_r1s0] + study
        adc_maps = [dir_adc] + study
        organ_masks = [dir_organs] + study
        tumour_masks = [dir_tumour] + study
        lymph_node_masks = [dir_lymph_nodes] + study

        region_masks = {
            "Healthy Tissue": db.volume(tumour_masks + ["healthy_tissue"]),
            "Tumour": db.volume(tumour_masks + ["tumour"]),
        }
        for organ_name in _TOTAL_MR_STRUCTURES.values():
            mask_name = organ_name
            if organ_name == "colon" and db.series(
                organ_masks, desc="colon_edited"
            ):
                mask_name = "colon_edited"
            elif organ_name == "colon":
                logging.warning(
                    "No edited colon mask found for %s; using the automatic "
                    "colon mask.",
                    study,
                )
            if not db.series(organ_masks, desc=mask_name):
                raise ValueError(
                    f"Missing {mask_name!r} mask for study {study}."
                )
            region_masks[organ_name] = db.volume(organ_masks + [mask_name])

        if not db.series(lymph_node_masks, desc="lymph_nodes"):
            raise ValueError(f"Missing lymph-node mask for study {study}.")
        region_masks["Lymph Nodes"] = db.volume(
            lymph_node_masks + ["lymph_nodes"]
        )

        r1_vol = db.volume(r1s0_maps + ["R1_vfa"])
        s0_vol = db.volume(r1s0_maps + ["S0_vfa"])
        if not db.series(adc_maps, desc="ADC"):
            raise ValueError(f"Missing ADC map for study {study}.")
        adc_vol = db.volume(adc_maps + ["ADC"])
        study_name = _study_name(r1_series)
        calculate_radiomics(
            r1_vol,
            s0_vol,
            adc_vol,
            region_masks,
            dir_output,
            study_name,
        )
        logging.info("Computed radiomics for %s.", study)


if __name__ == "__main__":
    BUILD = r"C:\Users\cmq26nc\neoadj\venvs\rectify\results_03\Patient_03_02"
    pipe.run_ppln(run, BUILD, PIPELINE)