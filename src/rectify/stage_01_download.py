"""
Automatic download of RECTIFY data from XNAT.
"""
import logging
from pathlib import Path

from miblab import pipe
from miblab_data.xnat import download_series

DATAPATH = Path(r"C:\Users\cmq26nc\neoadj\venvs\ppln-rectify\scans\Patient_03")


PIPELINE = 'rectify'

'''
DOWNLOAD_ALL = {
    'all_rectify_patients':{
        'project_id': "RECTIFY",
        "attr": {}, # download all    
    },
}
'''
DOWNLOAD_SUBJECT = {
    'all_rectify_patients':{
        'project_id': "RECTIFY",
        'subject_label':"RECTIFY_003",
        "attr": {}, # download all
        # 'attr': {
        #     "series_description": [
        #         'COR SSFSE',
        #         'Ax SSFSE', 
        #         'Sag T2 frFSE',
        #     ]
        # }      
    },
}

DOWNLOAD_SEQUENCES = {
    'all_rectify_patients':{
        'project_id': "RECTIFY",
        #'subject_label':"RECTIFY_001",
        'attr': {
            "series_description": [
                'COR SSFSE',
                'Ax SSFSE', 
                'Sag T2 frFSE',
            ]
        }      
    },
}


def run(build, logfile):

    dir_output = DATAPATH
    dir_ppln = Path(__file__).resolve().parents[2]

    for group, props in DOWNLOAD_SUBJECT.items():
        logging.info(f"Start downloading {group}.")
        subject_path = dir_output / props["project_id"] / props["subject_label"]
        if subject_path.is_dir():
            logging.info(
                f"Skipping {props['subject_label']}: already exists in {subject_path}."
            )
            continue

        try:
            download_series(
                xnat_url="https://qib.shef.ac.uk",
                output_dir=str(dir_output),
                log=True,
                #n_max=1, # FOR DEBUGGING
                n_max=None,  # FINAL RUN
                cred=dir_ppln / 'user_XNAT.txt',
                **props
            )
            logging.info(f"Success downloading {group}.")
        except:
            logging.exception(f"Error downloading {group}.")



if __name__=='__main__':
    BUILD = r"C:\Users\cmq26nc\neoadj\venvs\rectify\results_03\Patient_03_02"
    pipe.run_ppln(run, BUILD, PIPELINE)