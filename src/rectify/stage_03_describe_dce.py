"""
Create DCE descriptive maps
"""
import os
import logging

import dbdicom as db
import dcmri as dc

from miblab import pipe
from rectify.utils.DCE import compute_descriptive_dce_maps


PIPELINE = 'rectify'


def run(build, logfile):
    dir_input = os.path.join(build, PIPELINE, 'stage_02_data_harmonization')
    dir_output = pipe.stage_output_dir(build, PIPELINE, __file__)
    if not os.path.exists(dir_input):
        logging.error(f"{dir_input} does not exist")
        return

    # Loop over all DCE series
    for series in db.series(dir_input, contains='DISCO'):
        vol = db.volume(series, ['TriggerTime'])
        maps = dc.describe(vol.values[...,:60], n0=2)
        for desc, arr in maps.items():
            map_series = [dir_output] + series[1:3] + [desc]
            db.delete(map_series, not_exists_ok=True)
            db.write_volume((arr, vol.affine), map_series)


if __name__=='__main__':
    BUILD = r"C:\Users\cmq26nc\neoadj\venvs\rectify\results_03\Patient_03_02"
    pipe.run_ppln(run, BUILD, PIPELINE)

"""
 # Loop over all harmonized DCE studies, dce merged wth vfa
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
