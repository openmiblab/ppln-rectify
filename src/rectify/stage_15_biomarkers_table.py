"""Display and export a combined radiomics table."""

import os
from pathlib import Path

from miblab import pipe
from rectify.utils.radiomics import export_radiomics_table


PIPELINE = "rectify"


def run(build, logfile, previous_result_folders=()):
    dir_input = Path(build) / PIPELINE / "stage_13_compute_radiomics"
    if not dir_input.is_dir():
        raise FileNotFoundError(f"{dir_input} does not exist.")

    results_dirs = [dir_input]
    previous_builds_root = Path(build).parent
    for folder_name in previous_result_folders:
        previous_dir = (
            previous_builds_root
            / folder_name
            / PIPELINE
            / "stage_13_compute_radiomics"
        )
        if not previous_dir.is_dir():
            raise FileNotFoundError(
                f"Previous radiomics results folder does not exist: {previous_dir}"
            )
        results_dirs.append(previous_dir)

    csv_path = os.path.join(build, "radiomics_biomarkers.csv")
    export_radiomics_table(results_dirs, csv_path)


if __name__ == "__main__":
    from rectify.ppln import BUILD, PREVIOUS_RESULT_FOLDERS

    pipe.run_ppln(
        lambda build, logfile: run(
            build, logfile, PREVIOUS_RESULT_FOLDERS
        ),
        BUILD,
        PIPELINE,
    )