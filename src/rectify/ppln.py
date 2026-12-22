from pathlib import Path

from miblab import pipe
import rectify as ppln


PIPELINE = 'rectify'
BUILD = r"C:\Users\cmq26nc\neoadj\venvs\rectify\results_03\Patient_03_02"
DATAPATH = Path(r"C:\Users\cmq26nc\neoadj\venvs\ppln-rectify\scans\Patient_03")
PREVIOUS_RESULT_FOLDERS = [] #for csv table


def run(build, logfile):
    ppln.stage_01_download.run(build, logfile, DATAPATH)
    ppln.stage_02_data_harmonization.run(build, logfile, DATAPATH)
    ppln.stage_03_describe_dce.run(build, logfile)
    ppln.stage_04_dce_overlay.run(build, logfile)
    ppln.stage_05_autosegment_organs.run(build, logfile)
    ppln.stage_06_edit_autosegmentations.run(build, logfile)
    ppln.stage_07_r1s0_maps_whole.run(build, logfile)
    ppln.stage_08_segment_tumourht.run(build, logfile)
    ppln.stage_09_segment_lymphnodes.run(build, logfile)
    ppln.stage_10_segment_aif.run(build, logfile)
    ppln.stage_11_segmentation_overlay.run(build, logfile)
    ppln.stage_12_compute_adc.run(build, logfile)
    ppln.stage_13_compute_radiomics.run(build, logfile)
    ppln.stage_14_radiomics_hist.run(build, logfile)
    ppln.stage_15_biomarkers_table.run(
        build, logfile, PREVIOUS_RESULT_FOLDERS
    )


if __name__=='__main__':
    pipe.run_ppln(run, BUILD, PIPELINE)