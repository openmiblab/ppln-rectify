"""Autosegmentator for organs
    Tumour segmentation
    Manual editing of segmentation masks
    Overlay masks on anatomical images"""


import miblab
import numpy as np
import napari
import dbdicom as db
import math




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