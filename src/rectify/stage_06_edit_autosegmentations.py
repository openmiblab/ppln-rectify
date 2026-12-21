"""Open the colorectal masks for manual editing."""

import logging
import os

import dbdicom as db

from miblab import pipe
from rectify.utils.segmentation import edit_autosegmented_colorectal


PIPELINE = 'rectify'


def run(build, logfile):
    dir_input_maps = os.path.join(build, PIPELINE, 'stage_03_describe_dce')
    dir_input_masks = os.path.join(build, PIPELINE, 'stage_05_autosegment_organs')
    if not os.path.exists(dir_input_maps):
        logging.error(f"{dir_input_maps} does not exist")
        return
    if not os.path.exists(dir_input_masks):
        logging.error(f"{dir_input_masks} does not exist")
        return

    for sb_series in db.series(dir_input_maps, desc='Sb'):
        maps = [dir_input_maps] + sb_series[1:3]
        masks = [dir_input_masks] + sb_series[1:3]
        logging.info(f"Opening colorectal masks for manual editing for {sb_series[1:3]}.")
        edit_autosegmented_colorectal(maps, masks)


if __name__=='__main__':
    BUILD = r"C:\Users\cmq26nc\neoadj\venvs\rectify\results_03\Patient_03_02"
    pipe.run_ppln(run, BUILD, PIPELINE)