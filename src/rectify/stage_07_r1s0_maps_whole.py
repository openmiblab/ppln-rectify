"""Fit VFA R1/S0 maps and save scaled slice plots."""

import logging
import os

import dbdicom as db

from miblab import pipe
from rectify.utils.R1S0 import print_r1s0_maps, vfa_fit


PIPELINE = 'rectify'


def run(build, logfile):
    dir_input = os.path.join(build, PIPELINE, 'stage_02_data_harmonization')
    dir_output = pipe.stage_output_dir(build, PIPELINE, __file__)
    if not os.path.exists(dir_input):
        logging.error(f"{dir_input} does not exist")
        return

    for vfa_series in db.series(dir_input, desc='3D-VFA'):
        data = [dir_input] + vfa_series[1:3]
        maps = [dir_output] + vfa_series[1:3]
        logging.info(f"Fitting VFA R1/S0 maps for {vfa_series[1:3]}.")
        vfa_fit(maps, data=data)

        r1_vol = db.volume(maps + ['R1_vfa'])
        s0_vol = db.volume(maps + ['S0_vfa'])
        study_name = '_'.join(
            str(part[0] if isinstance(part, tuple) else part)
            for part in vfa_series[1:3]
        )
        imagepath = os.path.join(build, 'R1S0_maps', study_name)
        os.makedirs(imagepath, exist_ok=True)
        print_r1s0_maps(r1_vol, s0_vol, imagepath)
        logging.info(f"Saved R1/S0 plots under {imagepath}.")

if __name__=='__main__':
    BUILD = r"C:\Users\cmq26nc\neoadj\venvs\rectify\results_03\Patient_03_02"
    pipe.run_ppln(run, BUILD, PIPELINE)