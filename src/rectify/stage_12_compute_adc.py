"""Compute ADC maps from the diffusion-weighted series."""

import logging
import os

import dbdicom as db

from miblab import pipe
from rectify.utils.ADC import adc_map


PIPELINE = "rectify"


def run(build, logfile):
    dir_input = os.path.join(build, PIPELINE, "stage_02_data_harmonization")
    dir_maps = os.path.join(build, PIPELINE, "stage_03_describe_dce")
    if not os.path.exists(dir_input):
        raise FileNotFoundError(f"{dir_input} does not exist.")
    if not os.path.exists(dir_maps):
        raise FileNotFoundError(f"{dir_maps} does not exist.")

    dwi_series = db.series(dir_input, desc="Ax DWI")
    if not dwi_series:
        raise ValueError(f"No Ax DWI series found in {dir_input}.")

    for series in dwi_series:
        data = [dir_input] + series[1:3]
        maps = [dir_maps] + series[1:3]
        logging.info(f"Computing ADC for {series[1:3]}.")
        adc_map(data, maps)


if __name__ == "__main__":
    BUILD = r"C:\Users\cmq26nc\neoadj\venvs\rectify\results_03\Patient_03_02"
    pipe.run_ppln(run, BUILD, PIPELINE)