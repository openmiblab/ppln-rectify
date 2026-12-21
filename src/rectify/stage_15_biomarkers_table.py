"""Display and export a combined radiomics table."""

import os

from miblab import pipe
from rectify.utils.radiomics import export_radiomics_table


PIPELINE = "rectify"


def run(build, logfile):
    dir_input = os.path.join(
        build, PIPELINE, "stage_13_compute_radiomics"
    )
    if not os.path.exists(dir_input):
        raise FileNotFoundError(f"{dir_input} does not exist.")

    csv_path = os.path.join(build, "radiomics_biomarkers.csv")
    export_radiomics_table(dir_input, csv_path)


if __name__ == "__main__":
    BUILD = r"C:\Users\cmq26nc\neoadj\venvs\rectify\results_03\Patient_03_02"
    pipe.run_ppln(run, BUILD, PIPELINE)