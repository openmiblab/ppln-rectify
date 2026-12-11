"""Download data from XNAT
   Setup results and build paths
   Pull patient ID and whether scan is pre or post treatment"""

import os
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import miblab
import pydicom


@dataclass(frozen=True)
class PatientSetup:
    subject_id: str
    datapath: str
    imagepath: str
    checkpointspath: str
    resultspath: str
    data: list[str]
    maps: list[str]
    masks: list[str]


def setup_path(datapath: str, build_path: str, subj: str) -> PatientSetup:
    imagepath = os.path.join(build_path, "images")
    checkpointspath = os.path.join(build_path, "checkpoints")
    os.makedirs(imagepath, exist_ok=True)
    os.makedirs(checkpointspath, exist_ok=True)

    resultspath = os.path.join(build_path, "dicom")
    data = [resultspath, subj, "Data"]
    maps = [resultspath, subj, "Maps"]
    masks = [resultspath, subj, "Masks"]

    return PatientSetup(
        subject_id=subj,
        datapath=datapath,
        imagepath=imagepath,
        checkpointspath=checkpointspath,
        resultspath=resultspath,
        data=data,
        maps=maps,
        masks=masks,
    )


def get_dicom_patient_id(datapath: str) -> str:
    """Return the single Patient ID found across DICOM series in datapath."""
    if not os.path.isdir(datapath):
        raise ValueError(f"DICOM folder does not exist: {datapath}.")

    patient_ids = set()
    def raise_walk_error(error):
        raise error

    for directory, subdirectories, filenames in os.walk(
        datapath, onerror=raise_walk_error
    ):
        subdirectories.sort()
        dicom_files = sorted(
            filename for filename in filenames if filename.lower().endswith(".dcm")
        )
        if not dicom_files:
            continue

        dataset = pydicom.dcmread(
            os.path.join(directory, dicom_files[0]),
            stop_before_pixels=True,
            specific_tags=["PatientID"],
        )
        patient_id = str(getattr(dataset, "PatientID", "")).strip()
        if patient_id:
            patient_ids.add(patient_id)

    if not patient_ids:
        raise ValueError(f"No DICOM PatientID found in {datapath}.")

    if len(patient_ids) != 1:
        raise ValueError(
            f"Expected one PatientID in {datapath}; found {len(patient_ids)}."
        )

    return patient_ids.pop()


def setup_patient(datapath: str, build_path: str) -> PatientSetup:
    """Return the patient's ID and prepared paths as one setup object."""
    subject_id = get_dicom_patient_id(datapath)
    setup = setup_path(datapath, build_path, subject_id)
    print(subject_id)
    return setup


    
def check_env_path() -> str:
    """Put this project's source directory first on the import path."""
    print(sys.executable)
    project_root = next(
        (path for path in (Path.cwd(), *Path.cwd().parents) if (path / "pyproject.toml").is_file()),
        None,
    )
    if project_root is None:
        raise RuntimeError("Could not locate the project root (pyproject.toml) from the notebook directory.")
    source_path = str(project_root / "src")
    if source_path in sys.path:
        sys.path.remove(source_path)
    sys.path.insert(0, source_path)
    return source_path

