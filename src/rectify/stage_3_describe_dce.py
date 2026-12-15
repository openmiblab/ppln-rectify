"""
Create DCE descriptive maps
"""
import os
import logging

import dbdicom as db
import dcmri as dc

from miblab import pipe


PIPELINE = 'rectify'


def run(build, logfile):
    dir_input = os.path.join(build, PIPELINE, 'stage_2_data_harmonization')
    dir_output = pipe.stage_output_dir(build, PIPELINE, __file__)
    if not os.path.exists(dir_input):
        logging.error(f"{dir_input} does not exist")
        return

    # Loop over all DCE series
    for series in db.series(dir_input, contains='DISCO'):
        vol = db.volume(series, ['TriggerTime'])
        maps = dc.describe(vol.values, n0=10)
        for desc, arr in maps.items():
            map_series = [dir_output] + series[1:3] + [desc]
            db.write_volume((arr, vol.affine), map_series)


if __name__ == '__main__':
    build = r"C:\Users\md1spsx\Documents\Data"
    pipe.run_stage(run, build, PIPELINE, __file__)

