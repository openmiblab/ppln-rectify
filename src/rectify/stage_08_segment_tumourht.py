"""Create a tumour mask from manual VFA editing or S0 thresholds."""

import logging
import os

import dbdicom as db

from miblab import pipe
from rectify.utils.segmentation import segment_tumour_vfa


PIPELINE = 'rectify'


def run(build, logfile):
    dir_input_data = os.path.join(build, PIPELINE, 'stage_02_data_harmonization')
    dir_input_maps = os.path.join(build, PIPELINE, 'stage_07_r1s0_maps_whole')
    dir_output = pipe.stage_output_dir(build, PIPELINE, __file__)
    for dir_input in (dir_input_data, dir_input_maps):
        if not os.path.exists(dir_input):
            logging.error(f"{dir_input} does not exist")
            return

    vfa_series_list = db.series(dir_input_data, desc='3D-VFA')
    if not vfa_series_list:
        logging.error(f"No merged 3D-VFA series found in {dir_input_data}")
        return

    for vfa_series in vfa_series_list:
        data = [dir_input_data] + vfa_series[1:3]
        maps = [dir_input_maps] + vfa_series[1:3]
        masks = [dir_output] + vfa_series[1:3]
        vfa_vol = db.volume(data + ['3D-VFA'], 'FlipAngle')
        s0_vol = db.volume(maps + ['S0_vfa'])
        tumour_mask, healthy_tissue_mask, manually_segmented = segment_tumour_vfa(
            vfa_vol, s0_vol
        )

        for mask_name, mask in (
            ('tumour', tumour_mask),
            ('healthy_tissue', healthy_tissue_mask),
        ):
            mask_series = masks + [mask_name]
            db.delete(mask_series, not_exists_ok=True)
            db.write_volume(
                (mask, vfa_vol.affine),
                mask_series,
                ref=data + ['3D-VFA'],
            )
        if not healthy_tissue_mask.any():
            logging.warning(f"No healthy-tissue voxels found for {vfa_series[1:3]}.")
        method = 'manual' if manually_segmented else 'S0 threshold fallback'
        logging.info(
            f"Saved {method} tumour mask for {vfa_series[1:3]}."
        )

if __name__=='__main__':
    BUILD = r"C:\Users\cmq26nc\neoadj\venvs\rectify\results_03\Patient_03_02"
    pipe.run_ppln(run, BUILD, PIPELINE)