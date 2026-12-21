"""View and edit DCE data"""

import os

import nibabel as nib
import numpy as np
import napari
import miblab 
import dbdicom as db
import dcmri as dc
from collections import defaultdict


def draw_mask(
    array: np.ndarray,
    mask=None,
    name='ROI',
    contrast_limits=None,
    brush_size=None,
) -> np.ndarray:
    # Ensure it's a numpy array
    array = np.asarray(array).T

    # Initialize mask
    if mask is None:
        mask = np.zeros_like(array, dtype=np.uint8)
    else:
        mask = np.asarray(mask).T

    viewer = napari.Viewer() # start the napari viewer
    viewer.add_image(array, name='Data', blending="additive", contrast_limits=contrast_limits) #putting in bare minimum for variables
    labels_layer = viewer.add_labels(mask, name=name) # add an empty labels layer for drawing/segmentation
    viewer.layers.selection.active = labels_layer
    labels_layer.mode = 'paint'
    if brush_size is not None:
        labels_layer.brush_size = brush_size
    napari.run()  # start napari
    mask = (labels_layer.data > 0).astype(np.uint16) #extract mask only after closing napari
    viewer.close()
    return mask.T


def draw_mask_notebook(
    array: np.ndarray,
    mask=None,
    name='ROI',
    contrast_limits=None,
    brush_size=6,
) -> np.ndarray:
    # This assumes a cell has been run with %gui qt
    # 
    # # Ensure it's a numpy array
    array = np.asarray(array).T

    # Initialize mask
    if mask is None:
        mask = np.zeros_like(array, dtype=np.uint8)
    else:
        mask = np.asarray(mask).T

    # Start the napari viewer
    viewer = napari.Viewer()
    viewer.add_image(array, name='Data', blending="additive", contrast_limits=contrast_limits)

    # Add an empty labels layer for drawing
    labels_layer = viewer.add_labels(mask, name=name)

    # Set the brush tool as active.
    viewer.layers.selection.active = labels_layer
    labels_layer.mode = 'paint'
    labels_layer.brush_size = brush_size

    # Block execution strictly until THIS viewer window is closed
    viewer.show(block=True)

    # After closing napari, extract the mask
    mask = (labels_layer.data > 0).astype(np.uint16)

    # Explicitly close and clean up viewer memory/Qt resources
    viewer.close()

    return mask.T

def _dce_series(data):
    studies = [data]
    if data[2] != 'Pre-treatment':
        studies.append(data[:2] + ['Pre-treatment'])

    for study in studies:
        matches = db.series(study, desc='3D-DCE')
        if len(matches) > 1:
            raise ValueError(
                f"Multiple 3D-DCE series found in study {study[2]}."
            )
        if matches:
            return matches[0]

    raise ValueError(
        f"No 3D-DCE series found in studies "
        f"{', '.join(study[2] for study in studies)}."
    )


def view_dce_notebook(data):
    # This assumes a cell has been run with %gui qt

    # img, mask = 'S0_vfa_on_dce', "lung_left"
    # vol = db.volume(MAPS + [img])
    # mask_vol = db.volume(MASKS + [mask])
    # draw_mask(vol.values, mask_vol.values, name=mask, contrast_limits=[0, 5000])

    dce_series = _dce_series(data)
    vol = db.volume(dce_series, 'AcquisitionTime')
    viewer = napari.Viewer()
    viewer.add_image(vol.values.T, name='3D-DCE', contrast_limits=[0, 1000])

def compute_descriptive_dce_maps(data, maps):

    # Compute maps of descriptive parameters and save
    dce_series = _dce_series(data)
    dce_data = db.volume(dce_series, 'AcquisitionTime')
    dce_maps = dc.describe(dce_data.values)
    for par in dce_maps:
        par_vol = (dce_maps[par], dce_data.affine)
        par_series = maps + [par]
        db.delete(par_series, not_exists_ok=True) 
        db.write_volume(par_vol, par_series, ref=dce_series)

    print('Finished computing descriptive maps. Maps are saved in the MAPS series.')

def draw_arterial_inputs_notebook(maps, masks, notebook=True):

    # Draw right heart and pulmonary artery on SEmax
    ref_series = maps + ['SEmax']
    ref_vol = db.volume(ref_series) 

    # # Draw right heart for mdreg
    # # Not used at this stage
    # roi = 'input'
    # mask_array = draw_mask(ref_vol.values, name=roi)  
    # mask_vol = (mask_array, ref_vol.affine)
    # mask_series = MASKS + [roi]
    # db.delete(mask_series, not_exists_ok=True)
    # db.write_volume(mask_vol, mask_series, ref=ref_series)

    # Draw AIF
    roi = 'pulmonary_artery'
    if notebook:
        mask_array = draw_mask_notebook(
            ref_vol.values, name=roi, brush_size=2
        )
    else:
        mask_array = draw_mask(
            ref_vol.values, name=roi, brush_size=2
        )
    mask_vol = (mask_array, ref_vol.affine)
    mask_series = masks + [roi]
    db.delete(mask_series, not_exists_ok=True)
    db.write_volume(mask_vol, masks + [roi], ref=ref_series)

    #Overlay the DCE map on an anatomical background

def align_t1_with_dce(datapath, maps):
    t1_series = db.series(datapath, contains='PROPELLER')
    if len(t1_series) != 1:
        raise ValueError(
            f"Expected one T1 PROPELLER series in {datapath!r}; "
            f"found {len(t1_series)}: {t1_series}"
        )

    t1_map_series = maps + ['T1_propeller_on_dce']
    db.delete(t1_map_series, not_exists_ok=True)

    # Slice the anatomical T1 volume on DCE
    dce_Sb_vol = db.volume(maps + ['Sb'])
    t1_vol = db.volume(t1_series[0])
    t1_on_dce_vol = t1_vol.slice_like(dce_Sb_vol)

    # Save aligned T1 volume
    dce_series = maps + ['3D-DCE-MOCO']
    db.write_volume(
        (t1_on_dce_vol.values, dce_Sb_vol.affine),
        t1_map_series,
        ref=dce_series,
    )

    build_path = os.path.dirname(maps[0])
    os.makedirs(build_path, exist_ok=True)
    nifti_path = os.path.join(build_path, 'T1_propeller_on_dce.nii.gz')
    nib.save(
        nib.Nifti1Image(np.asarray(t1_on_dce_vol.values), dce_Sb_vol.affine),
        nifti_path,
    )

    viewer = napari.Viewer()
    viewer.add_image(dce_Sb_vol.values.T, name='DCE Sb')
    viewer.add_image(
        t1_on_dce_vol.values.T,
        name='T1 PROPELLER on DCE',
        blending='translucent',
        opacity=0.5,
    )
    napari.run()
