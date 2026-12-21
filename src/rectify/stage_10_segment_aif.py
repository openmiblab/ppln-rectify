import os
import logging

import dbdicom as db

from miblab import pipe
from rectify.utils.DCE import draw_arterial_inputs_notebook


PIPELINE = 'rectify'


def run(build, logfile):
    dir_input_maps = os.path.join(build, PIPELINE, 'stage_03_describe_dce')
    dir_output = pipe.stage_output_dir(build, PIPELINE, __file__)
    if not os.path.exists(dir_input_maps):
        logging.error(f"{dir_input_maps} does not exist")
        return

    se_max_series = db.series(dir_input_maps, desc='SEmax')
    if not se_max_series:
        logging.error(f"No SEmax series found in {dir_input_maps}")
        return

    for series in se_max_series:
        maps = [dir_input_maps] + series[1:3]
        masks = [dir_output] + series[1:3]
        logging.info(f"Opening AIF editor for {series[1:3]}.")
        draw_arterial_inputs_notebook(maps, masks, notebook=False)

if __name__=='__main__':
    BUILD = r"C:\Users\cmq26nc\neoadj\venvs\rectify\results_03\Patient_03_02"
    pipe.run_ppln(run, BUILD, PIPELINE)