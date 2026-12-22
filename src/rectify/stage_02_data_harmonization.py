"""
Create clean database
"""
from pathlib import Path
import os
import zipfile

import logging
import tempfile

from tqdm import tqdm
import dbdicom as db

from miblab import pipe


PIPELINE = 'rectify'


def _copy_series(source, clean_study, all_clean_series):
    for series in db.series(source):
        clean_series = clean_study + [series[-1]]
        if clean_series in all_clean_series:
            continue
        db.copy(series, clean_series)


def run(build, logfile, datapath):
    dir_output = pipe.stage_output_dir(build, PIPELINE, __file__)
    downloadpath = Path(datapath) / 'RECTIFY'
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

        if not all_zip_series:
            _copy_series(patient, clean_study, all_clean_series)
            continue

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

                _copy_series(extract_to, clean_study, all_clean_series)


if __name__=='__main__':
    from rectify.ppln import BUILD, DATAPATH

    pipe.run_ppln(
        lambda build, logfile: run(build, logfile, DATAPATH),
        BUILD,
        PIPELINE,
    )

