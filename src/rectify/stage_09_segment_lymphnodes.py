"""Open a manual lymph-node editor on the merged VFA images."""

import logging
import os

import dbdicom as db
import numpy as np

from miblab import pipe
from rectify.utils.segmentation import draw_vfa_mask


PIPELINE = 'rectify'


def run(build, logfile):
    dir_input = os.path.join(build, PIPELINE, 'stage_02_data_harmonization')
    dir_output = pipe.stage_output_dir(build, PIPELINE, __file__)
    if not os.path.exists(dir_input):
        logging.error(f"{dir_input} does not exist")
        return

    vfa_series_list = db.series(dir_input, desc='3D-VFA')
    if not vfa_series_list:
        logging.error(f"No merged 3D-VFA series found in {dir_input}")
        return

    for vfa_series in vfa_series_list:
        data = [dir_input] + vfa_series[1:3]
        vfa_vol = db.volume(data + ['3D-VFA'], 'FlipAngle')
        lymph_node_mask = draw_vfa_mask(vfa_vol, name='Lymph nodes')
        masks = [dir_output] + vfa_series[1:3]
        mask_series = masks + ['lymph_nodes']
        db.delete(mask_series, not_exists_ok=True)
        db.write_volume(
            (lymph_node_mask.astype(np.uint8), vfa_vol.affine),
            mask_series,
            ref=data + ['3D-VFA'],
        )
        if not np.any(lymph_node_mask):
            logging.info(
                f"No lymph-node voxels were painted; saved an empty mask for "
                f"{vfa_series[1:3]}."
            )
        else:
            logging.info(
                f"Saved lymph-node mask for {vfa_series[1:3]} "
                f"({np.count_nonzero(lymph_node_mask)} voxels)."
            )

if __name__=='__main__':
    BUILD = r"C:\Users\cmq26nc\neoadj\venvs\rectify\results_03\Patient_03_02"
    pipe.run_ppln(run, BUILD, PIPELINE)