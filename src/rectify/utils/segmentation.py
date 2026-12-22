"""Autosegmentator for organs
    Tumour segmentation
    Manual editing of segmentation masks
    Overlay masks on anatomical images"""

import logging
import math
import os
import re

import dbdicom as db
import matplotlib.pyplot as plt
import napari
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from vreg.mod_affine import affine_reslice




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

    import nibabel as nib
    from totalsegmentator.map_to_binary import class_map
    from totalsegmentator.python_api import totalsegmentator

    total_mr_labels = class_map['total_mr']
    for label_value, expected_name in _TOTAL_MR_STRUCTURES.items():
        actual_name = total_mr_labels.get(label_value)
        if actual_name != expected_name:
            raise ValueError(
                f"total_mr label {label_value} is {actual_name!r}, "
                f"expected {expected_name!r}."
            )

    input_vol = nib.Nifti1Image(np.asarray(ref_vol.values), ref_vol.affine)
    label_vol = totalsegmentator(
        input_vol, ml=True, task='total_mr', device='cpu'
    )
    label_arr = np.asarray(label_vol.dataobj).astype(np.int16, copy=False)
    total_mr_series = masks + ['total_mr']
    db.delete(total_mr_series, not_exists_ok=True) 
    if not db.series(masks[:3]):
        db.delete(masks[:3], not_exists_ok=True)
    db.write_volume(
        (label_arr, label_vol.affine), total_mr_series, ref=ref_series
    )

    for label_value in _TOTAL_MR_STRUCTURES:
        mask_name = total_mr_labels[label_value]
        mask_arr = (label_arr == label_value).astype(np.int16)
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
    from .DCE import draw_mask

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


def draw_vfa_mask(vfa_volume, name='ROI', reference_flip_angle=2, s0_vol=None):
    """Draw a mask on one selected flip-angle volume from merged VFA data."""
    if 'FlipAngle' not in vfa_volume.dims:
        raise ValueError("The merged VFA volume has no FlipAngle dimension.")

    flip_angle_dim = vfa_volume.dims.index('FlipAngle')
    flip_angle_axis = 3 + flip_angle_dim
    vfa_values = np.asarray(vfa_volume.values)
    if flip_angle_axis >= vfa_values.ndim:
        raise ValueError("The merged VFA volume has no flip-angle data axis.")
    flip_angles = np.asarray(
        vfa_volume.coords[flip_angle_dim], dtype=float
    ).reshape(-1)
    if vfa_values.shape[flip_angle_axis] != flip_angles.size:
        raise ValueError("VFA flip-angle coordinates do not match the volume.")

    reference_indices = np.flatnonzero(
        np.isclose(flip_angles, reference_flip_angle)
    )
    if reference_indices.size != 1:
        raise ValueError(
            f"Expected one VFA volume at {reference_flip_angle:g} degrees, "
            f"found {reference_indices.size}."
        )

    reference_image = np.take(
        vfa_values,
        int(reference_indices[0]),
        axis=flip_angle_axis,
    )
    if reference_image.ndim != 3:
        raise ValueError(
            f"Expected a 3D VFA reference image, got shape {reference_image.shape}."
        )
    if s0_vol is not None:
        s0 = np.asarray(s0_vol.values)
        if s0.shape != reference_image.shape:
            raise ValueError(
                f"S0 shape {s0.shape} does not match the 3D VFA shape "
                f"{reference_image.shape}."
            )
        if not np.allclose(vfa_volume.affine, s0_vol.affine):
            raise ValueError(
                "The VFA reference and S0 volumes have different affines."
            )

    display_image = reference_image.T
    viewer = napari.Viewer()
    viewer.add_image(
        display_image,
        name=f"VFA {reference_flip_angle:g} degrees",
    )
    labels_layer = viewer.add_labels(
        np.zeros(display_image.shape, dtype=np.uint8),
        name=name,
    )
    labels_layer.selected_label = 1
    viewer.layers.selection.active = labels_layer
    labels_layer.mode = 'paint'
    viewer.show(block=True)
    manual_mask = (np.asarray(labels_layer.data) > 0).T
    viewer.close()

    if manual_mask.shape != reference_image.shape:
        raise ValueError(
            f"Manual mask shape {manual_mask.shape} does not match "
            f"the VFA shape {reference_image.shape}."
        )
    return manual_mask.astype(np.uint8)


def segment_tumour_vfa(vfa_volume, s0_vol, reference_flip_angle=2):
    """Use a Napari tumour mask when painted, otherwise threshold S0."""
    manual_mask = draw_vfa_mask(
        vfa_volume,
        name='Tumour',
        reference_flip_angle=reference_flip_angle,
        s0_vol=s0_vol,
    )
    s0 = np.asarray(s0_vol.values)

    from .R1S0 import _build_s0_3d_masks

    automatic_mask, healthy_tissue_mask = _build_s0_3d_masks(s0)
    if np.any(manual_mask):
        healthy_tissue_mask = healthy_tissue_mask & ~manual_mask
        return (
            manual_mask.astype(np.uint8),
            healthy_tissue_mask.astype(np.uint8),
            True,
        )
    if not np.any(automatic_mask):
        raise ValueError(
            "No tumour voxels were painted and the S0 threshold algorithm "
            "produced an empty tumour mask."
        )
    return (
        automatic_mask.astype(np.uint8),
        healthy_tissue_mask.astype(np.uint8),
        False,
    )


_OVERLAY_PIPELINE = 'rectify'
_T1_DESCRIPTION = 'Sag T1 PROPELLER'
_TUMOUR_COLOR = 'orange'
_LYMPH_NODE_COLOR = 'blue'


def _overlay_study_name(series):
    parts = []
    for part in series[1:3]:
        if isinstance(part, tuple):
            part = part[0]
        parts.append(re.sub(r'[<>:"/\\|?*]+', '_', str(part)))
    return '_'.join(parts)


def _aligned_mask(mask_vol, reference_vol, mask_name):
    mask = np.asarray(mask_vol.values)
    reference = np.asarray(reference_vol.values)
    if mask.ndim != 3:
        raise ValueError(f"Mask {mask_name!r} must be 3D, got shape {mask.shape}.")
    if reference.ndim != 3:
        raise ValueError(
            f"Reference image must be 3D, got shape {reference.shape}."
        )

    if mask.shape == reference.shape and np.allclose(
        mask_vol.affine, reference_vol.affine
    ):
        return mask > 0

    aligned, affine = affine_reslice(
        mask,
        mask_vol.affine,
        reference_vol.affine,
        output_shape=reference.shape,
        order=0,
    )
    if aligned.shape != reference.shape or not np.allclose(
        affine, reference_vol.affine
    ):
        raise ValueError(
            f"Could not align mask {mask_name!r} to the reference image."
        )
    return aligned > 0


def _save_slice_grid(image_vol, overlays, save_as, title):
    image = np.asarray(image_vol.values)
    if image.ndim != 3:
        raise ValueError(
            f"Expected a 3D image for {title!r}, got shape {image.shape}."
        )
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        raise ValueError(f"Image for {title!r} has no finite pixel values.")
    if not image.shape[2]:
        raise ValueError(f"Image for {title!r} contains no slices.")

    vmin, vmax = np.percentile(finite, [1, 99])
    if vmax <= vmin:
        vmin = float(np.min(finite))
        vmax = float(np.max(finite))
        if vmax <= vmin:
            vmax = vmin + 1

    for label, mask, _ in overlays:
        if mask.shape != image.shape:
            raise ValueError(
                f"Overlay {label!r} shape {mask.shape} does not match "
                f"image shape {image.shape}."
            )

    n_slices = image.shape[2]
    columns = min(4, n_slices)
    rows = math.ceil(n_slices / columns)
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(4 * columns, 3.5 * rows),
        squeeze=False,
    )
    fig.suptitle(title)

    for slice_index, ax in enumerate(axes.flat[:n_slices]):
        ax.imshow(
            image[:, :, slice_index].T,
            cmap='gray',
            origin='upper',
            vmin=vmin,
            vmax=vmax,
        )
        for label, mask, color in overlays:
            layer = mask[:, :, slice_index].T
            if np.any(layer):
                ax.imshow(
                    np.ma.masked_where(~layer, layer),
                    cmap=ListedColormap([color]),
                    alpha=0.45,
                    interpolation='nearest',
                    vmin=0,
                    vmax=1,
                )
        ax.set_title(f"Slice {slice_index + 1}")
        ax.axis('off')

    for ax in axes.flat[n_slices:]:
        ax.axis('off')

    legend = [
        Patch(facecolor=color, label=label)
        for label, _, color in overlays
    ]
    fig.legend(
        handles=legend,
        loc='lower center',
        ncol=min(4, len(legend)),
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(save_as, dpi=100)
    plt.close(fig)


def save_segmentation_overlays(build):
    """Create mask-over-image slice grids in buildpath."""
    dir_input_data = os.path.join(
        build, _OVERLAY_PIPELINE, 'stage_02_data_harmonization'
    )
    dir_input_r1 = os.path.join(
        build, _OVERLAY_PIPELINE, 'stage_07_r1s0_maps_whole'
    )
    dir_input_organs = os.path.join(
        build, _OVERLAY_PIPELINE, 'stage_05_autosegment_organs'
    )
    dir_input_tumour = os.path.join(
        build, _OVERLAY_PIPELINE, 'stage_08_segment_tumourht'
    )
    dir_input_lymph_nodes = os.path.join(
        build, _OVERLAY_PIPELINE, 'stage_09_segment_lymphnodes'
    )
    for dir_input in (
        dir_input_data,
        dir_input_r1,
        dir_input_organs,
        dir_input_tumour,
        dir_input_lymph_nodes,
    ):
        if not os.path.exists(dir_input):
            logging.error(f"{dir_input} does not exist")
            return

    r1_series_list = db.series(dir_input_r1, desc='R1_vfa')
    if not r1_series_list:
        logging.error(f"No R1_vfa series found in {dir_input_r1}")
        return

    for r1_series in r1_series_list:
        study = r1_series[1:3]
        data = [dir_input_data] + study
        r1_maps = [dir_input_r1] + study
        organ_masks = [dir_input_organs] + study
        tumour_masks = [dir_input_tumour] + study
        lymph_node_masks = [dir_input_lymph_nodes] + study

        t1_series = db.series(data, contains=_T1_DESCRIPTION)
        if len(t1_series) != 1:
            logging.error(
                f"Expected one {_T1_DESCRIPTION} series for {study}, "
                f"found {len(t1_series)}."
            )
            continue

        organ_volumes = {}
        missing_organs = []
        for organ_name in _TOTAL_MR_STRUCTURES.values():
            series_name = organ_name
            if organ_name == 'colon' and db.series(
                organ_masks, desc='colon_edited'
            ):
                series_name = 'colon_edited'
            elif organ_name == 'colon':
                logging.warning(
                    f"No edited colon mask found for {study}; using the "
                    "automatic colon mask."
                )
            if not db.series(organ_masks, desc=series_name):
                missing_organs.append(series_name)
            else:
                organ_volumes[organ_name] = (
                    series_name,
                    db.volume(organ_masks + [series_name]),
                )
        if missing_organs:
            logging.error(
                f"Missing organ masks for {study}: {missing_organs}."
            )
            continue

        if not db.series(tumour_masks, desc='tumour'):
            logging.error(f"Missing tumour mask for {study}.")
            continue
        if not db.series(lymph_node_masks, desc='lymph_nodes'):
            logging.error(f"Missing lymph-node mask for {study}.")
            continue

        r1_vol = db.volume(r1_maps + ['R1_vfa'])
        t1_vol = db.volume(t1_series[0])
        organ_layers_r1 = [
            (
                organ_name,
                _aligned_mask(source_vol, r1_vol, series_name),
                _TOTAL_MR_COLORS[organ_name],
            )
            for organ_name, (series_name, source_vol) in organ_volumes.items()
        ]
        organ_layers_t1 = [
            (
                organ_name,
                _aligned_mask(source_vol, t1_vol, series_name),
                _TOTAL_MR_COLORS[organ_name],
            )
            for organ_name, (series_name, source_vol) in organ_volumes.items()
        ]
        tumour_layer = (
            'Tumour',
            _aligned_mask(
                db.volume(tumour_masks + ['tumour']),
                t1_vol,
                'tumour',
            ),
            _TUMOUR_COLOR,
        )
        lymph_node_layer = (
            'Lymph nodes',
            _aligned_mask(
                db.volume(lymph_node_masks + ['lymph_nodes']),
                t1_vol,
                'lymph_nodes',
            ),
            _LYMPH_NODE_COLOR,
        )
        study_name = _overlay_study_name(r1_series)
        outputs = (
            (
                r1_vol,
                organ_layers_r1,
                os.path.join(build, f"{study_name}_organs_on_R1.png"),
                "Organ masks on R1",
            ),
            (
                t1_vol,
                [lymph_node_layer],
                os.path.join(build, f"{study_name}_lymph_nodes_on_T1.png"),
                "Lymph nodes on T1",
            ),
            (
                t1_vol,
                [tumour_layer],
                os.path.join(build, f"{study_name}_tumour_on_T1.png"),
                "Tumour on T1",
            ),
            (
                t1_vol,
                organ_layers_t1 + [lymph_node_layer, tumour_layer],
                os.path.join(build, f"{study_name}_all_masks_on_T1.png"),
                "Organ, lymph-node, and tumour masks on T1",
            ),
        )
        for image_vol, overlays, save_as, title in outputs:
            _save_slice_grid(image_vol, overlays, save_as, title)
            logging.info(f"Saved overlay image to {save_as}.")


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

def manually_segment_ax_t2(datapath, build_path):


    ax_t2_series = db.series(datapath, desc="Ax T2 frFSE") #using dbdicom to find the dicom file with series description corresponding to desc, might need changed for each patient if naming conventions change 
    if len(ax_t2_series) != 1: #ensures there are no duplicates as the notebook creates copies of dicom file folders sometimes
        raise ValueError(
            f"Expected one Ax T2 frFSE series in {datapath}, "
            f"found {len(ax_t2_series)}."
        )

    ax_t2_volume = db.volume(ax_t2_series[0]) #convert series to 3D volume
    ax_t2_stack = np.asarray(ax_t2_volume.values.T) #asarray changes the volume to a numpy array then transpose so the numpy array is slices first (slice, row, column) so slices can be segmented iteratively
    if ax_t2_stack.ndim != 3: #Ensures all 3 dimensions (i.e. multiple slices) are used
        raise ValueError(
            f"Expected a 3D Ax T2 volume, got shape {ax_t2_stack.shape}."
        )

    viewer = napari.Viewer() #opens the 3D array in Napari
    viewer.add_image(ax_t2_stack, name="Ax T2 frFSE")
    labels_layer = viewer.add_labels( #assign layer to segmentyed pixels
        np.zeros(ax_t2_stack.shape, dtype=np.uint8),
        name="axial T2 manual segmentation",
    )
    labels_layer.selected_label = 1
    viewer.layers.selection.active = labels_layer
    labels_layer.mode = "paint"
   
    viewer.show(block=True) # wait until the user closes Napari before copying and saving the labels.
    ax_t2_labels = labels_layer.data.copy()
    viewer.close()

    ax_t2_mask = ax_t2_labels > 0
    print(f"Painted voxels: {np.count_nonzero(ax_t2_mask)}")
    ax_t2_segmented = np.where(
        ax_t2_mask, ax_t2_stack, 0
    ).astype(ax_t2_stack.dtype)

    os.makedirs(build_path, exist_ok=True) #ensuring everything goes to the reuslts folder
    labels_path = os.path.join(build_path, "ax_t2_frFSE_labels.npy") 
    segmented_path = os.path.join(build_path, "ax_t2_frFSE_segmented.npy")
    np.save(labels_path, ax_t2_labels) #saves mask
    np.save(segmented_path, ax_t2_segmented) #saves segmented image
    print(f"Saved labels to: {labels_path}")
    print(f"Saved segmented volume to: {segmented_path}")

    edited_slice_indices = np.flatnonzero(np.any(ax_t2_mask, axis=(1, 2)))

    def show_slice_grid(slice_indices, title):
        columns = 4
        rows = math.ceil(len(slice_indices) / columns)
        fig, axes = plt.subplots(
            rows, columns, figsize=(14, 3.5 * rows), squeeze=False
        )
        fig.suptitle(title)

        for slice_index, ax in zip(slice_indices, axes.flat):
            ax.imshow(ax_t2_stack[slice_index], cmap="gray")
            overlay = np.ma.masked_where(
                ~ax_t2_mask[slice_index], ax_t2_mask[slice_index]
            )
            ax.imshow(overlay,cmap="viridis",alpha=0.5,vmin=0,vmax=1, interpolation="nearest",) #vmax is 1 and not 255 as gradient not useful
            ax.set_title(f"Axial T2 slice {slice_index + 1}")
            ax.axis("off")

        for ax in axes.flat[len(slice_indices):]:
            ax.axis("off")

        fig.tight_layout()
        plt.show()

    show_slice_grid(
        range(ax_t2_stack.shape[0]),
        "",
    )

    if edited_slice_indices.size == 0:
        print("No slices have been edited.")
    else:
        show_slice_grid(edited_slice_indices, "Edited Ax T2 slices")

    return ax_t2_labels

def manually_segment_ax_dwi(datapath, build_path): #add to this if more dwi planes are used, especially sagittal. Coronal still may not be used for segmentation or analysis
    import math

    ax_dwi_series = db.series(datapath, desc="Ax DWI") #again using dbdicom to find the dicom file with series description, these can all be easily viewed in the notebook
    if len(ax_dwi_series) != 1: #ensures there are no duplicates as the notebook creates copies of dicom file folders sometimes (again)
        raise ValueError(
            f"Expected one Ax DWI series in {datapath}, "
            f"found {len(ax_dwi_series)}."
        )

    ax_dwi_volume = db.volume(ax_dwi_series[0]) #3D volume
    ax_dwi_stack = np.asarray(ax_dwi_volume.values.T) #transpose so the numpy array is slices first (slice, row, column) so slices can be segmented iteratively
    if ax_dwi_stack.ndim != 3: #Ensures all 3 dimensions (rows slices) are used
        raise ValueError(
            f"Expected a 3D Ax DWI volume, got shape {ax_dwi_stack.shape}." #.shape returns the dimensions of the array, e.g. (slices, rows, columns) (slices first when transposed which is what we want)
        )

    viewer = napari.Viewer() #opens the 3D array in napari
    viewer.add_image(ax_dwi_stack, name="Ax DWI") #adds the data as an image layer to napari
    labels_layer = viewer.add_labels( #assign layer to segmented pixels
        np.zeros(ax_dwi_stack.shape, dtype=np.uint8), #sets all pixel/voxel values to 0, to be differentiated from painted/segmentated values of 1 later
        name="axial DWI manual segmentation",
    )
    labels_layer.selected_label = 1 #see np.zeros comment, defaults to painting on the first layer
    viewer.layers.selection.active = labels_layer
    labels_layer.mode = "paint"
   
    viewer.show(block=True) # wait until I close napari before saving labels.
    ax_dwi_labels = labels_layer.data.copy() #copy layer labels
    viewer.close()

    ax_dwi_mask = ax_dwi_labels > 0 #boolean mask where 0 is false and anything else (in this case that can only be 1) as true
    print(f"Painted voxels: {np.count_nonzero(ax_dwi_mask)}") #just what it says, counting nonzero painted voxels gives segmented voxels
    ax_dwi_segmented = np.where(ax_dwi_mask, ax_dwi_stack, 0).astype(ax_dwi_stack.dtype) #np.where creates an array of the same shape as the stack array, with values from the stack where the mask is True and 0 elsewhere
    #.astype ensures that array has the same data type as the stack array

    os.makedirs(build_path, exist_ok=True) #ensuring everything goes to the reuslts folder
    labels_path = os.path.join(build_path, "ax_dwi_labels.npy") #construct paths for the napari files in the results folder
    segmented_path = os.path.join(build_path, "ax_dwi_segmented.npy")
    np.save(labels_path, ax_dwi_labels) #saves mask
    np.save(segmented_path, ax_dwi_segmented) #saves segmented image
    print(f"Saved labels to: {labels_path}")
    print(f"Saved segmented volume to: {segmented_path}")

    edited_slice_indices = np.flatnonzero(np.any(ax_dwi_mask, axis=(1, 2))) # np.any checks each slice for one painted pixel, allows later exclusion of nonpainted slices in the notebook grid
    #np.flatnonzero retunrs the indices of the slices with painted pixels

    def show_slice_grid(slice_indices, title): #formats the grid of results in the notebook
        columns = 4
        rows = math.ceil(len(slice_indices) / columns)
        fig, axes = plt.subplots(
            rows, columns, figsize=(14, 3.5 * rows), squeeze=False
        )
        fig.suptitle(title) #suptitle is the overall title (super title)

        for slice_index, ax in zip(slice_indices, axes.flat): #pairs slice indices with axis for individual subplots, axes.flat does this by converting the 2D grid to a 1D iterator
            ax.imshow(ax_dwi_stack[slice_index], cmap="gray") #specify gray or it goes a greenish map that is hard to see where segmentations have been drawn
            overlay = np.ma.masked_where( #masked array hides unpainted pixels in the overlay
                ~ax_dwi_mask[slice_index], ax_dwi_mask[slice_index]
            )
            ax.imshow(overlay,cmap="viridis",alpha=0.5,vmin=0,vmax=1, interpolation="nearest",) #vmax is 1 and not 255 as gradient not useful
            ax.set_title(f"Axial DWI slice {slice_index + 1}")
            ax.axis("off") #hides visible x and y axis labels and lines

        for ax in axes.flat[len(slice_indices):]:
            ax.axis("off")

        fig.tight_layout()
        plt.show()

    show_slice_grid(
        range(ax_dwi_stack.shape[0]), #display every slice in the volume, edited or not. the.shape[0] dentoes slices, 1 would respresent rows and 2 columns
        "", #make title invisible, can't just delete it as the function requires the title variable so this works just as well
    )

    if edited_slice_indices.size == 0: #self-explanatory
        print("No slices have been edited.")
    else:
        show_slice_grid(edited_slice_indices, "Edited Ax DWI slices")

    return ax_dwi_labels