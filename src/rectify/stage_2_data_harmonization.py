"""
Create clean database
"""
from pathlib import Path
import os
import shutil
import zipfile

import logging
import tempfile

from tqdm import tqdm
import dbdicom as db

from miblab import pipe


PIPELINE = 'rectify'


def run(build, logfile):
    dir_output = pipe.stage_output_dir(build, PIPELINE, __file__)
    downloadpath = os.path.join(build, 'rectify', 'stage_1_download', 'RECTIFY')
    if not os.path.exists(downloadpath):
        return

    # Loop over all patients
    patients = [f.path for f in os.scandir(downloadpath) if f.is_dir()]
    for patient in tqdm(patients, desc='Building clean database'):

        pat_id = os.path.basename(patient)
        visit = 'Baseline'

        # If the study already exists, continue to the next
        clean_study = [dir_output, pat_id, (visit, 0)]
        all_clean_series = db.series(dir_output)

        # Find all zip series in the experiment and sort by series number
        all_zip_series = [
            str(p) for p in Path(patient).rglob("*") if p.is_file() and p.suffix.lower() == ".zip"
        ] 

        # Extract all series of the patient
        for zip_series in all_zip_series:
            with tempfile.TemporaryDirectory() as extract_to:
                
                # Extract series to a temporary folder
                try:
                    with zipfile.ZipFile(os.path.join(patient, zip_series), 'r') as zip_ref:
                        zip_ref.extractall(extract_to)
                except Exception as e:
                    logging.error(f"Patient {pat_id} - error extracting {zip_series[:-4]}: {e}")
                    continue

                # Copy series to clean database
                for series in db.series(extract_to):
                    clean_series = clean_study + [series[-1]]
                    if clean_series in all_clean_series:
                        continue
                    db.copy(series, clean_series)


if __name__ == '__main__':
    build = r"C:\Users\md1spsx\Documents\Data\rectify"
    pipe.run_stage(run, build, PIPELINE, __file__)

