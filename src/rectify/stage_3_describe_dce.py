"""
Create DCE descriptive maps
"""
import os
import logging

import dbdicom as db

from miblab import pipe
from rectify.utils.DCE import compute_descriptive_dce_maps



PIPELINE = 'rectify'


def run(build, logfile):
    dir_input = os.path.join(build, PIPELINE, 'stage_2_data_harmonization')
    dir_output = pipe.stage_output_dir(build, PIPELINE, __file__)
    if not os.path.exists(dir_input):
        logging.error(f"{dir_input} does not exist")
        return

    # Loop over all harmonized DCE studies
    dce_studies = []
    seen_studies = set()
    for series in db.series(dir_input, desc='3D-DCE'):
        study = tuple(series[1:3])
        if study not in seen_studies:
            seen_studies.add(study)
            dce_studies.append(study)

    for patient_id, visit in dce_studies:
        data = [dir_input, patient_id, visit]
        maps = [dir_output, patient_id, visit]
        try:
            compute_descriptive_dce_maps(data, maps)
        except ValueError as exc:
            logging.error("Could not compute descriptive DCE maps: %s", exc)
"""
 # Loop over all harmonized DCE studies, in this case I mean after merging the DCE and VFA into 1 series
    dce_studies = []
    seen_studies = set()
    for series in db.series(dir_input, desc='3D-DCE'):
        study = tuple(series[1:3])
        if study not in seen_studies:
            seen_studies.add(study)
            dce_studies.append(study)

    for patient_id, visit in dce_studies:
        data = [dir_input, patient_id, visit]
        maps = [dir_output, patient_id, visit]
        try:
            compute_descriptive_dce_maps(data, maps)
        except ValueError as exc:
            logging.error("Could not compute descriptive DCE maps: %s", exc)
"""
if __name__ == '__main__':
    build = r"C:\Users\md1spsx\Documents\Data"
    pipe.run_stage(run, build, PIPELINE, __file__)



