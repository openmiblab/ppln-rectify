from miblab import pipe

import rectify as ppln


PIPELINE = 'rectify'


def run(build, logfile):
    ppln.stage_1_download.run(build, logfile)
    ppln.stage_2_data_harmonization.run(build, logfile)
    ppln.stage_3_describe_dce.run(build, logfile)
    ppln.stage_4_dce_overlay.run(build, logfile)


if __name__=='__main__':
    BUILD = r"C:\Users\md1spsx\Documents\Data"
    pipe.run_ppln(run, BUILD, PIPELINE)