"""Autosegmentator for organs
    Tumour segmentation
    Manual editing of segmentation masks
    Overlay masks on anatomical images"""


import miblab
import numpy as np
import napari
import dbdicom as db




_TOTAL_MR_STRUCTURES = {
    13: 'small_bowel',
    14: 'duodenum',
    15: 'colon',
    16: 'urinary_bladder',
    17: 'prostate',
}

_TOTAL_MR_COLORS = {
    'small_bowel': 'red',
    'duodenum': 'cyan',
    'colon': 'lime',
    'urinary_bladder': 'magenta',
    'prostate': 'yellow',
}


def autosegment_colorectal(maps, masks):
    """Run total_mr and save its label volume and selected organ masks."""
    ref_series = maps + ['Sb']
    ref_vol = db.volume(ref_series) 

    from totalsegmentator.map_to_binary import class_map

    total_mr_labels = class_map['total_mr']
    for label_value, expected_name in _TOTAL_MR_STRUCTURES.items():
        actual_name = total_mr_labels.get(label_value)
        if actual_name != expected_name:
            raise ValueError(
                f"total_mr label {label_value} is {actual_name!r}, "
                f"expected {expected_name!r}."
            )

    label_vol = miblab.totseg(ref_vol, cutoff=0.01, task='total_mr', device='cpu')
    total_mr_series = masks + ['total_mr']
    db.delete(total_mr_series, not_exists_ok=True) 
    if not db.series(masks[:3]):
        db.delete(masks[:3], not_exists_ok=True)
    db.write_volume(label_vol, total_mr_series, ref=ref_series)

    for label_value in _TOTAL_MR_STRUCTURES:
        mask_name = total_mr_labels[label_value]
        mask_arr = (np.asarray(label_vol.values) == label_value).astype(np.int16)
        mask_series = masks + [mask_name]
        db.delete(mask_series, not_exists_ok=True) 
        db.write_volume((mask_arr, label_vol.affine), mask_series, ref=ref_series)

    print('Finished TotalSegmentator total_mr segmentation and saved the selected organ masks.')


def view_total_mr_masks_notebook(maps, masks):
    """Display the TotalSegmentator masks together in a Napari viewer."""
    from napari.utils.colormaps import DirectLabelColormap

    ref_vol = db.volume(maps + ['Sb'])
    image = np.asarray(ref_vol.values)
    if image.ndim != 3:
        raise ValueError("The Sb reference volume must be three-dimensional.")

    mask_arrays = {}
    for mask_name in _TOTAL_MR_STRUCTURES.values():
        mask_vol = db.volume(masks + [mask_name])
        mask = np.asarray(mask_vol.values)
        if mask.shape != image.shape:
            raise ValueError(
                f"Mask {mask_name!r} shape {mask.shape} does not match "
                f"the Sb reference shape {image.shape}."
            )
        if not np.allclose(mask_vol.affine, ref_vol.affine):
            raise ValueError(
                f"Mask {mask_name!r} and the Sb reference have different affines."
            )
        mask_arrays[mask_name] = (mask > 0).astype(np.uint8)

    viewer = napari.Viewer()
    viewer.add_image(image.T, name='Sb')
    for mask_name, mask in mask_arrays.items():
        viewer.add_labels(
            mask.T,
            name=mask_name,
            colormap=DirectLabelColormap(
                color_dict={
                    0: 'transparent',
                    1: _TOTAL_MR_COLORS[mask_name],
                    None: 'transparent',
                }
            ),
        )
        print(f"{mask_name}: {np.count_nonzero(mask)} voxels")
    viewer.show(block=True)
    return viewer


def edit_autosegmented_colorectal(maps, masks):

    # Edit colorectal on baseline image
    ref_series = maps + ['Sb']
    ref_vol = db.volume(ref_series) 

    # Edit  ROIs
    masks_to_edit = ['colon']
    for mask in masks_to_edit:
        mask_array = db.volume(masks + [mask]).values
        mask_array = draw_mask(ref_vol.values, mask=mask_array, name=mask)
        mask_vol = (mask_array, ref_vol.affine)
        mask_series = masks + [f"{mask}_edited"]
        db.delete(mask_series, not_exists_ok=True)
        db.write_volume(mask_vol, mask_series, ref=ref_series)

    print('Finished editing colon segmentations. Edited masks are saved in the MASKS series.')


def edit_autosegmented_colorectal_notebook(maps, masks):
    # Note this may also work in the script, just has not been tested
    # If it works, can remove the other function and just use this one for both script and notebook

    # Edit colorectal on baseline image
    ref_series = maps + ['Sb']
    ref_vol = db.volume(ref_series) 

    # Edit colon ROIs
    masks_to_edit = ['colon']
    for mask in masks_to_edit:
        mask_array = db.volume(masks + [mask]).values
        mask_array = draw_mask_notebook(ref_vol.values, mask=mask_array, name=mask)
        mask_vol = (mask_array, ref_vol.affine)
        mask_series = masks + [f"{mask}_edited"]
        db.delete(mask_series, not_exists_ok=True)
        db.write_volume(mask_vol, mask_series, ref=ref_series)

    print('Finished editing colon segmentations. Edited masks are saved in the MASKS series.')