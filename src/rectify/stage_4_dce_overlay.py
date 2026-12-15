"""
Create clean database
"""
import os
import logging

import dbdicom as db

from miblab import pipe
from rectify.utils.miblab_plot import volume_to_mosaic


PIPELINE = 'rectify'


def run(build, logfile):

    # Inputs and outputs
    dir_input_data = os.path.join(build, PIPELINE, 'stage_2_data_harmonization')
    dir_input_maps = os.path.join(build, PIPELINE, 'stage_3_describe_dce')
    dir_output = pipe.stage_output_dir(build, PIPELINE, __file__)
    for dir_input in [dir_input_data, dir_input_maps]:
        if not os.path.exists(dir_input):
            logging.error(f"{dir_input} does not exist")
            return       

    underlay = 'Ax T2 frFSE'
    overlay = 'SEmax'
    # Loop over all DCE maps
    for series_over in db.series(dir_input_maps, desc=overlay):

        # find corresponding underlay
        study_under = [dir_input_data] + series_over[1:3]
        series_under = db.series(study_under, contains=underlay)
        if series_under == []:
            logging.error(f"No underlay {underlay} for {series_over[1:]}")
            continue
        series_under = series_under[0]

        # Read data and reslice
        vol_under = db.volume(series_under)
        vol_over = db.volume(series_over).slice_like(vol_under)

        # outputfile
        png = f"Patient__{series_over[1]}_Study__{series_over[2]}_Series__{series_over[3]}.png"

        volume_to_mosaic(
            vol_under.values,
            save_as = os.path.join(dir_output, png),
            overlay = vol_over.values,
        )
    

if __name__ == '__main__':
    build = r"C:\Users\md1spsx\Documents\Data"
    pipe.run_stage(run, build, PIPELINE, __file__)

