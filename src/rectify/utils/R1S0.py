"""Generate Raw R1 and S0 maps
    Show R1 and S0 maps with 1% of top signals removed for better visualisation"""


import numpy as np
import os
import miblab
import numpyradiomics as npr
import dcmri as dc
import matplotlib.pyplot as plt
from numpyradiomics import dro
from numpyradiomics import firstorder
from numpyradiomics import firstorder_units
import dbdicom as db







def vfa_fit(maps, data=None):
    R1_series = maps + ['R1_vfa'] #adding the new maps to exisrting maps (should be empty initially)
    S0_series = maps + ['S0_vfa']
    db.delete(R1_series, not_exists_ok=True) #delete duplicates
    db.delete(S0_series, not_exists_ok=True)
    
    # Get input data
    moco_series = maps + ['3D-VFA-MOCO']
    moco_available = db.series(
        maps[:3],
        desc='3D-VFA-MOCO',
    )
    if moco_available:
        vfa_series = moco_series
    else:
        data_series = data if data is not None else maps[:2] + ['Data']
        if not db.series(data_series, desc='3D-VFA'):
            raise ValueError(
                f"Neither 3D-VFA-MOCO was found in {maps[:3]} nor 3D-VFA "
                f"in {data_series}."
            )
        vfa_series = data_series + ['3D-VFA']
        print("Motion-corrected VFA not found; fitting the original 3D-VFA series.")
    vfa_volume = db.volume(vfa_series, 'FlipAngle')
    tr_sec = db.unique('RepetitionTime', vfa_series)[0]/1000 #get the unique repetition time for each series, change from ms to s
    vfa_array = vfa_volume.values #signal value array
    fa_deg = vfa_volume.coords[0] #flip angle should be first
    S0_max = 10 * np.amax(vfa_array) / np.sin(np.deg2rad(np.min(fa_deg))) #largest signal divided by smallest flip angle in radians
    R1_max = 40 # corresponds to a min T1 of 0.1 should maybe change this? ask about it
    bounds = ([0,0], [R1_max, S0_max])
    
    # Compute linear and save results
    R1_array, S0_array = dc.vfa_linear(vfa_array, fa_deg, tr_sec, bounds, verbose=0)
    # Diagnose whether the fitted S0 values are reaching the upper bound
    s0 = np.asarray(S0_array, dtype=float)
    valid_s0 = s0[np.isfinite(s0) & (s0 > 0)]

    print(f"Flip angles (degrees): {np.asarray(fa_deg, dtype=float)}")
    print(f"S0 upper bound: {S0_max:.6g}")

    if valid_s0.size == 0:
        print("No finite, positive S0 values to summarize.")
    else:
        percentiles = np.percentile(valid_s0, [50, 95, 99, 99.9, 100])
        print(
            "S0 percentiles (50, 95, 99, 99.9, 100): "
            f"{percentiles}"
        )

        near_bound = valid_s0 >= 0.99 * S0_max
        print(
            f"Positive finite voxels within 1% of S0 upper bound: "
            f"{np.count_nonzero(near_bound)} / {valid_s0.size} "
            f"({100 * np.mean(near_bound):.4f}%)"
        )
    db.write_volume((R1_array, vfa_volume.affine), R1_series, ref=vfa_series)
    db.write_volume((S0_array, vfa_volume.affine), S0_series, ref=vfa_series)

    # # Compute nonlinear and save results
    # R1_array, S0_array = dc.vfa_nonlinear(vfa_array, fa_deg, tr_sec, bounds, verbose=0)
    # db.write_volume((R1_array, vfa_volume.affine), MAPS + ['R1_vfa_nonlin'], ref=vfa_series)
    # db.write_volume((S0_array, vfa_volume.affine), MAPS + ['S0_vfa_nonlin'], ref=vfa_series)







def view_vfa_maps(maps):
    """Display the fitted VFA R1 and S0 maps together in Napari."""
    r1_vol = db.volume(maps + ['R1_vfa'])
    s0_vol = db.volume(maps + ['S0_vfa'])

    viewer = napari.Viewer()
    viewer.add_image(r1_vol.values.T, name='R1_vfa', colormap='viridis')
    viewer.add_image(s0_vol.values.T, name='S0_vfa', colormap='magma')
    return viewer


def _positive_percentile_vmax(array, percentile=99):
    positive_values = array[np.isfinite(array) & (array > 0)]
    if positive_values.size == 0:
        raise ValueError("Map contains no finite positive values to display.")
    return float(np.percentile(positive_values, percentile))


def _build_s0_3d_masks(
    s0,
    s0_tumour_low_threshold=3000,
    s0_tumour_high_threshold=7000,
    tumour_roi=(slice(150, 250), slice(200, 300), slice(17, 35)),
    ht_roi=(slice(100, 400), slice(50, 450), slice(1, 50)),
):
    """Build tumour and healthy-tissue masks from S0 thresholds and ROIs."""
    if s0.ndim != 3:
        raise ValueError("S0 volume must be three-dimensional.")
    if s0_tumour_low_threshold >= s0_tumour_high_threshold:
        raise ValueError(
            "The low S0 threshold must be less than the high S0 threshold."
        )
    if len(tumour_roi) != 3 or len(ht_roi) != 3:
        raise ValueError("Tumour and healthy-tissue ROIs must each contain three slices.")
    if not all(
        isinstance(roi_slice, slice)
        for roi_slice in (*tumour_roi, *ht_roi)
    ):
        raise TypeError("ROI values must be slice objects.")

    finite = np.isfinite(s0)
    tumour_roi_mask = np.zeros(s0.shape, dtype=bool)
    tumour_roi_mask[tumour_roi] = True
    s0_tumour_mask = tumour_roi_mask & finite & (
        (s0 <= s0_tumour_low_threshold) | (s0 >= s0_tumour_high_threshold)
    )

    ht_roi_mask = np.zeros(s0.shape, dtype=bool)
    ht_roi_mask[ht_roi] = True
    s0_ht_mask = ht_roi_mask & finite & (
        (s0 > s0_tumour_low_threshold) & (s0 < s0_tumour_high_threshold)
    )

    return s0_tumour_mask, s0_ht_mask


def print_r1s0_maps(r1_vol, s0_vol, imagepath):
    """Plot fitted R1 and S0 slices with 99th-percentile display limits."""
    r1 = np.asarray(r1_vol.values)
    s0 = np.asarray(s0_vol.values)
    if r1.ndim != 3 or s0.ndim != 3 or r1.shape != s0.shape:
        raise ValueError("R1 and S0 volumes must have matching 3D shapes.")

    n_slices = r1.shape[2]
    if n_slices == 0:
        raise ValueError("R1 and S0 volumes contain no slices to display.")
    n_rows = (n_slices + 1) // 2

    r1_min, r1_max = 0, _positive_percentile_vmax(r1)
    s0_min, s0_max = 0, _positive_percentile_vmax(s0)

    fig, axes = plt.subplots(
        n_rows, 4,
        figsize=(16, 4 * n_rows),
        squeeze=False,
    )

    for slice_index in range(n_slices):
        row = slice_index // 2
        first_col = (slice_index % 2) * 2

        r1_image = axes[row, first_col].imshow(
            r1[:, :, slice_index].T, cmap='magma', origin='upper',
            vmin=r1_min, vmax=r1_max,
        )
        axes[row, first_col].set_title(
            f'R1 - slice {slice_index + 1} (99th percentile scale)'
        )
        axes[row, first_col].axis('off')
        fig.colorbar(r1_image, ax=axes[row, first_col])

        s0_image = axes[row, first_col + 1].imshow(
            s0[:, :, slice_index].T, cmap='magma', origin='upper',
            vmin=s0_min, vmax=s0_max,
        )
        axes[row, first_col + 1].set_title(
            f'S0 - slice {slice_index + 1} (99th percentile scale)'
        )
        axes[row, first_col + 1].axis('off')
        fig.colorbar(s0_image, ax=axes[row, first_col + 1])

    if n_slices % 2:
        for col in range(2, 4):
            axes[-1, col].axis('off')

    fig.tight_layout()
    fig.savefig(os.path.join(imagepath, 'R1_S0_slices_scaled.png'))
    plt.show()


def s0guide(s0_vol):
    """Print a labelled grid to help decide on S0 thresholding."""
    s0 = np.asarray(s0_vol.values)
    if s0.ndim != 3:
        raise ValueError("S0 volume must be three-dimensional.")

    s0_min, s0_max = 0, _positive_percentile_vmax(s0)

    slice_number = 20  #show every n slices
    slice_index = slice_number - 1  # python indices start at 0

    if slice_index >= s0.shape[2]:
        raise IndexError(f"S0 has only {s0.shape[2]} slices.")

    grid_step = 30  # Label and draw grid lines every 10 voxels
    row_count, column_count = s0.shape[:2]

    fig, ax = plt.subplots(figsize=(10, 8))

    image = ax.imshow(
        s0[:, :, slice_index].T,
        cmap="viridis",
        origin="upper",
        vmin=s0_min,
        vmax=s0_max,
        interpolation="nearest",
    )

    fig.colorbar(image, ax=ax, label="S0")
    ax.set_xticks(np.arange(0, row_count, grid_step))
    ax.set_yticks(np.arange(0, column_count, grid_step))
    ax.grid(which="major", color="white", linewidth=0.5, alpha=0.6)
    fig.set_figheight(10)
    fig.set_figwidth(10)

    ax.set_xlabel("Row index (axis 0)")
    ax.set_ylabel("Column index (axis 1)")
    ax.set_title(f"S0 — slice {slice_number}")
    plt.tight_layout()
    plt.show()


def s0_3d_mask(
    r1_vol,
    s0_vol,
    IMAGEPATH,
    s0_tumour_low_threshold=3000,
    s0_tumour_high_threshold=7000,
    tumour_roi=(slice(150, 250), slice(200, 300), slice(17, 35)),
    ht_roi=(slice(100, 400), slice(50, 450), slice(1, 50)),
    glcm_bin_width=25,
):
    s0 = np.asarray(s0_vol.values)
    s0_tumour_mask, s0_ht_mask = _build_s0_3d_masks(
        s0,
        s0_tumour_low_threshold,
        s0_tumour_high_threshold,
        tumour_roi,
        ht_roi,
    )

    s0tumourfeats = npr.firstorder(s0,s0_tumour_mask,voxelVolume=1,binWidth=5,voxelArrayShift=0,extend=True)
    glcm_features = npr.glcm(
    s0,
    s0_tumour_mask,
    binCount=64,
)

    units = firstorder_units(intensity_unit='Arbitrary Units',voxel_unit='voxels')
    print(f"Mean S0 in Tumour = {s0tumourfeats['Mean']:.4f}", units['Mean'])
    print(f"Median S0 in Tumour = {s0tumourfeats['Median']:.4f}", units['Median']) 
    print(f"Standard Deviation of S0 in Tumour = {s0tumourfeats['StandardDeviation']:.4f}", units['StandardDeviation']) 
    print(f"Tumour Heterogeneity: {s0tumourfeats['Heterogeneity']:.4f}", units['Heterogeneity']) 
    print(f"Top 5% Tumour S0: {s0tumourfeats['95Percentile']:.4f}", units['95Percentile'])
    print(f"Top 10% Tumour S0: {s0tumourfeats['90Percentile']:.4f}", units['90Percentile'])
    print(f"Bottom 10% Tumour S0: {s0tumourfeats['10Percentile']:.4f}", units['10Percentile'])
    print(f"Bottom 5% Tumour S0: {s0tumourfeats['05Percentile']:.4f}", units['05Percentile'])

    print("\nGLCM features in Tumour (S0)")
    for feature_name, feature_value in glcm_features.items():
        print(f"{feature_name} = {feature_value:.4f}")

    s0htfeats = npr.firstorder(s0,s0_ht_mask,voxelVolume=1,binWidth=5,voxelArrayShift=0,extend=True)
    print('') #space
    print(f"Mean S0 in Healthy Tissue = {s0htfeats['Mean']:.4f}", units['Mean'])
    print(f"Median S0 in Healthy Tissue = {s0htfeats['Median']:.4f}", units['Median']) 
    print(f"Standard Deviation of S0 in Healthy Tissue = {s0htfeats['StandardDeviation']:.4f}", units['StandardDeviation']) 
    print(f"Top 5% Healthy Tissue S0 = {s0htfeats['95Percentile']:.4f}", units['95Percentile'])
    print(f"Top 10% Healthy Tissue S0 = {s0htfeats['90Percentile']:.4f}", units['90Percentile'])
    print(f"Bottom 10% Healthy Tissue S0 = {s0htfeats['10Percentile']:.4f}", units['10Percentile'])
    print(f"Bottom 5% Healthy Tissue S0 = {s0htfeats['05Percentile']:.4f}", units['05Percentile'])

def _total_mr_masks_in_sb_space(r1_vol, s0_vol, maps, masks):
    """Align R1/S0 and TotalSegmentator masks to Sb space."""
    reference_vol = db.volume(maps + ['Sb'])
    r1_on_sb = r1_vol.slice_like(reference_vol)
    s0_on_sb = s0_vol.slice_like(reference_vol)
    reference_shape = np.asarray(reference_vol.values).shape
    r1_on_sb_values = np.asarray(r1_on_sb.values)
    s0_on_sb_values = np.asarray(s0_on_sb.values)

    if r1_on_sb_values.shape != reference_shape:
        raise ValueError(
            f"Aligned R1 shape {r1_on_sb_values.shape} does not match "
            f"Sb shape {reference_shape}."
        )
    if s0_on_sb_values.shape != reference_shape:
        raise ValueError(
            f"Aligned S0 shape {s0_on_sb_values.shape} does not match "
            f"Sb shape {reference_shape}."
        )
    if not np.allclose(r1_on_sb.affine, reference_vol.affine):
        raise ValueError("Aligned R1 and Sb have different affines.")
    if not np.allclose(s0_on_sb.affine, reference_vol.affine):
        raise ValueError("Aligned S0 and Sb have different affines.")

    mask_arrays = {}
    for mask_name in _TOTAL_MR_STRUCTURES.values():
        mask_vol = db.volume(masks + [mask_name])
        mask = np.asarray(mask_vol.values) > 0
        if mask.shape != reference_shape:
            raise ValueError(
                f"Mask {mask_name!r} shape {mask.shape} does not match "
                f"Sb shape {reference_shape}."
            )
        if not np.allclose(mask_vol.affine, reference_vol.affine):
            raise ValueError(
                f"Mask {mask_name!r} and Sb have different affines."
            )
        mask_arrays[mask_name] = mask

    return r1_on_sb_values, s0_on_sb_values, mask_arrays, reference_vol


def r1_3d_stats(
    r1_vol,
    s0_vol,
    maps,
    masks,
    s0_tumour_low_threshold=3000,
    s0_tumour_high_threshold=7000,
    tumour_roi=(slice(150, 250), slice(200, 300), slice(17, 35)),
    ht_roi=(slice(100, 400), slice(50, 450), slice(1, 50)),
): #get r1 features in the same masks as tumnour and healthy tissue as s0

    r1 = np.asarray(r1_vol.values)
    s0 = np.asarray(s0_vol.values)
    if s0.shape != r1.shape:
        raise ValueError(f"S0 shape {s0.shape} does not match R1 shape {r1.shape}.")

    s0_tumour_mask, s0_ht_mask = _build_s0_3d_masks(
        s0,
        s0_tumour_low_threshold,
        s0_tumour_high_threshold,
        tumour_roi,
        ht_roi,
    )
    for name, mask in (
        ("tumour", s0_tumour_mask),
        ("healthy tissue", s0_ht_mask),
    ):
        if not np.any(mask):
            raise ValueError(f"The {name} mask contains no voxels.")
        if not np.all(np.isfinite(r1[mask])):
            raise ValueError(f"R1 contains non-finite values inside the {name} mask.")

    r1tumourfeats = npr.firstorder(
        r1, s0_tumour_mask,
        voxelVolume=1, binWidth=5, voxelArrayShift=0, extend=True,
    )
    r1htfeats = npr.firstorder(
        r1, s0_ht_mask,
        voxelVolume=1, binWidth=5, voxelArrayShift=0, extend=True,
    )

    feature_labels = {
        "Mean": "Mean",
        "Median": "Median",
        "StandardDeviation": "Standard Deviation",
        "Heterogeneity": "Heterogeneity",
        "95Percentile": "Top 5%",
        "90Percentile": "Top 10%",
        "10Percentile": "Bottom 10%",
        "05Percentile": "Bottom 5%",
    }
    r1units = firstorder_units(intensity_unit="/s", voxel_unit="voxels")
    for region, features in (
        ("Tumour", r1tumourfeats),
        ("Healthy Tissue", r1htfeats),
    ):
        for key, label in feature_labels.items():
            print(f"{label} R1 in {region} = {features[key]:.4f}", r1units[key])

    r1_on_sb, _, total_mr_masks, _ = _total_mr_masks_in_sb_space(
        r1_vol, s0_vol, maps, masks
    )
    for mask_name, mask in total_mr_masks.items():
        if not np.any(mask):
            print(f"Skipping {mask_name} R1 statistics: mask contains no voxels.")
            continue
        valid_mask = mask & np.isfinite(r1_on_sb)
        if not np.any(valid_mask):
            print(f"Skipping {mask_name} R1 statistics: no finite R1 values.")
            continue
        if np.count_nonzero(valid_mask) != np.count_nonzero(mask):
            excluded = np.count_nonzero(mask) - np.count_nonzero(valid_mask)
            print(f"Excluding {excluded} non-finite R1 voxels from {mask_name}.")

        features = npr.firstorder(
            r1_on_sb, valid_mask,
            voxelVolume=1, binWidth=5, voxelArrayShift=0, extend=True,
        )
        print(f"\nR1 statistics in {mask_name}")
        for key, label in feature_labels.items():
            print(f"{label} R1 in {mask_name} = {features[key]:.4f}", r1units[key])