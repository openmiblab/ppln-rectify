""" Data cleaning
    Merge VFA and DCE images"""

import os
import re
import json
import dbdicom as db

def harmonize_dce_data_v2(datapath, data):
    dce_series = db.series(datapath, contains='PERFUSION DISCO')
    if not dce_series:
        print(
            "No series containing 'PERFUSION DISCO' was found. "
            "DCE harmonisation was skipped."
        )
        return

    dce = dce_series[0]
    patient_id = dce[1]
    if patient_id != data[1]:
        raise ValueError(
            f"DCE series belongs to patient {patient_id}; expected {data[1]}."
        )

    harmonized_dce = data + ['3D-DCE']
    db.delete(harmonized_dce, not_exists_ok=True)

    # Merge DCE into the series expected by the rest of the pipeline.
    db.copy(dce, harmonized_dce)
    acq_time = db.values(
        harmonized_dce, 'TriggerTime', dims=['SliceLocation', 'TriggerTime']
    )
    db.edit(
        harmonized_dce,
        {'AcquisitionTime': acq_time / 1000},
        dims=['SliceLocation', 'TriggerTime'],
    )

    print('Finished harmonising available DCE data.')

def harmonize_vfa_data_v2(datapath, data):

    expected_fa = [2, 4, 10, 20, 30]
    missing_fa = []
    patient_id = data[1]
    vfa_series = data + ['3D-VFA']
    
    for fa in expected_fa:
        fa_series = db.series(datapath, contains=f'flip {fa}')
        if fa_series == []:
            missing_fa.append(fa)
        else:
            fa_series = fa_series[0]
            source_patient_id = fa_series[1]
            if source_patient_id != patient_id:
                raise ValueError(
                    f"VFA series for flip angle {fa} belongs to patient "
                    f"{source_patient_id}; expected {patient_id}."
                )
            new_series = data + [f'3D-VFA ({fa})']
            db.copy(fa_series, new_series)
            db.edit(new_series, {'FlipAngle': fa})
            db.move(new_series, vfa_series)

    # Note to read as one array
    # vol = db.volume(vfa_series, 'FlipAngle') # (x, y, z, FA)

    return



    fa_series = {}
    missing_flip_angles = []
    for fa in [2, 4, 10, 20, 30]: #all present rectify flip angles, these shoudln't need changed
        matches = [
            series
            for series in all_vfa_series
            if re.search(
                rf'\bflip[\s_]*{fa}(?!\d)',
                str(series[-1][0]),
                flags=re.IGNORECASE,
            )
            and not str(series[-1][0]).casefold().endswith('_copy')
        ]
        if len(matches) == 1:
            fa_series[fa] = matches[0]
        elif len(matches) > 1:
            raise ValueError(
                f"Found multiple source VFA series for flip angle {fa}: "
                f"{[series[-1][0] for series in matches]}."
            )
        else:
            missing_flip_angles.append(fa)

    if missing_flip_angles: # applies if even one perfusion flip angle is missing, useful check with fa 4 having a slightly different file name than the others (missing an underscore before the number)
        raise ValueError(
            f"No VFA series found for flip angle(s): {missing_flip_angles}."
        )

    with open(os.path.join(datapath, 'dbtree.json'), encoding='utf-8') as f:
        dbtree = json.load(f)

    def source_series_label(series):
        source_files = db.register.files(dbtree, series)
        if not source_files:
            raise ValueError(f"No DICOM files found for series: {series}.")
        series_description = series[-1][0]
        source_folder = os.path.relpath(source_files[0], datapath).split(os.sep, 1)[0]
        return (
            f"SeriesDescription: {series_description}; "
            f"source folder: {source_folder}"
        )

    # If the outputs exists, delete them first
    vfa_series = data + ['3D-VFA']
    db.delete(vfa_series, not_exists_ok=True)

    # Merge VFA into 1 series to simplify analysis
    # Write the correct flip angle in each series
    for fa, source_series in fa_series.items():
        staged_series = data + [f'3D-VFA-{fa}']
        db.delete(staged_series, not_exists_ok=True)
        print(f"Merging {source_series_label(source_series)}")
        db.copy(source_series, staged_series)
        db.edit(staged_series, {'FlipAngle':fa})
        db.move(staged_series, vfa_series)


def harmonize_data(datapath, data):

    harmonize_dce_data_v2(datapath, data)
    harmonize_vfa_data_v2(datapath, data)

    print('Finished harmonising available data. VFA flip angles are merged into one series and DCE data is harmonised.')
