"""Create histograms from the stage-13 radiomics voxel data."""

import os

from miblab import pipe
from rectify.utils.radiomics import r1s0_hist


PIPELINE = "rectify"


def run(build, logfile):
    dir_input = os.path.join(
        build, PIPELINE, "stage_13_compute_radiomics"
    )
    if not os.path.exists(dir_input):
        raise FileNotFoundError(f"{dir_input} does not exist.")

    suffix = "_radiomics_voxels.npz"
    voxel_files = sorted(
        name for name in os.listdir(dir_input) if name.endswith(suffix)
    )
    if not voxel_files:
        raise FileNotFoundError(
            f"No radiomics voxel data found in {dir_input}."
        )

    for filename in voxel_files:
        study_name = filename[: -len(suffix)]
        r1s0_hist(
            os.path.join(dir_input, filename),
            build,
            study_name,
        )


if __name__ == "__main__":
    BUILD = r"C:\Users\cmq26nc\neoadj\venvs\rectify\results_03\Patient_03_02"
    pipe.run_ppln(run, BUILD, PIPELINE)