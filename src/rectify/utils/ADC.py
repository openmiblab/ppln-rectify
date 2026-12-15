"""Compute ADC images Using DWI scans
    Compute ADC radiomic stats"""

from collections import defaultdict
import dbdicom as db
import dbdicom.dataset as dbdataset
import matplotlib.pyplot as plt
import napari
import pydicom
import numpy as np

#Defining log fit used in ADC equation, ADC=-(1/b_1-b_0) * log(S_1/S_0)
#Rearrange to S_1=S_0*e^(-b*ADC) so the slope of log(S_1/S_0) against the b-values gives -ADC
def _fit_adc(signal, b_values):
    b_values = np.asarray(b_values, dtype=float)
    if signal.shape[-1] != b_values.size or b_values.size < 2:
        raise ValueError(
            "ADC fitting requires at least two signal values with matching b-values."
        )
    if np.any(~np.isfinite(b_values)) or np.any(b_values < 0):
        raise ValueError("Diffusion b-values must be finite and non-negative.")

    valid = np.all(np.isfinite(signal) & (signal > 0), axis=-1)
    log_signal = np.zeros(signal.shape, dtype=float)
    np.log(
        signal,
        out=log_signal,
        where=np.isfinite(signal) & (signal > 0),
    )
    centered_b = b_values - np.mean(b_values)
    denominator = np.sum(centered_b**2)
    if denominator == 0:
        raise ValueError("ADC fitting requires at least two distinct b-values.")

    slope = np.sum(
        (log_signal - np.mean(log_signal, axis=-1, keepdims=True))
        * centered_b,
        axis=-1,
    ) / denominator
    adc = np.zeros(signal.shape[:-1], dtype=np.float32)
    adc[valid] = np.maximum(-slope[valid], 0)
    return adc


#Apparent diffusion coefficient maps for dwi images against T2 images
def adc_map(datapath, maps):
    """Create an ADC map from the axial DWI series in its native image space."""
    dwi_series = db.series(datapath, desc='Ax DWI') #will update this to fetch more in later datasets if they have more than one plane of dwi images
    if len(dwi_series) != 1: #also upadte this when/if >1 dim
        raise ValueError(
            f"Expected exactly one series named 'Ax DWI'; found {len(dwi_series)}."
        )
    if not db.series(maps[:3]): #chacks resultspath, SUBJ, and 'Maps' are present/valid
        raise ValueError(
            "The Maps study is empty. Run compute_descriptive_maps(DATA, MAPS) "
            "before adc_map so dbdicom can create the ADC series."
        )

    images_by_slice = defaultdict(lambda: defaultdict(list)) #group image arrays by MRI slice selection gradient
    baseline_datasets = {}
    orientation = None #these 3 lines are just starting values changed by images and data
    pixel_shape = None
    missing_b_locations = set() #track unknown b-value slices
    explicit_zero_locations = set() #track slices with b=0

    #read images and check their orientation, ensuring there are no unexpected image rotations 
    for filename in db.files(dwi_series[0]): 
        ds = pydicom.dcmread(filename)
        image_orientation = np.asarray(ds.ImageOrientationPatient, dtype=float)
        if orientation is None:
            orientation = image_orientation
        elif not np.allclose(image_orientation, orientation, atol=1e-5):
            raise ValueError("Ax DWI images do not share a consistent orientation.")

        #calculate slice position wrt scan direction
        normal = np.cross(orientation[:3], orientation[3:]) 
        normal /= np.linalg.norm(normal)
        slice_location = round(
            float(np.dot(np.asarray(ds.ImagePositionPatient, dtype=float), normal)),
            3,
        )

        #read b and perform checks for 0 and missing values
        raw_b_value = getattr(ds, 'DiffusionBValue', None)
        if raw_b_value is None:
            b_value = 0.0
            missing_b_locations.add(slice_location)
        else:
            b_value = float(raw_b_value)
            if b_value == 0:
                explicit_zero_locations.add(slice_location)

        #read pixel data and filter for 2D images only
        image = dbdataset.pixel_data(ds)
        if image.ndim != 2:
            raise ValueError("Ax DWI series must contain single-frame 2D images.")
        if pixel_shape is None:
            pixel_shape = image.shape
        elif image.shape != pixel_shape:
            raise ValueError("Ax DWI images do not share a consistent matrix size.")

        ##group images in slice and b-value groups
        images_by_slice[slice_location][b_value].append(image)
        if b_value == 0:
            baseline_datasets[slice_location] = ds

    #check each series containsthese slice and b-value groups
    if not images_by_slice:
        raise ValueError("The 'Ax DWI' series contains no images.")
    slice_locations = sorted(images_by_slice)
    b_values = sorted({b for per_slice in images_by_slice.values() for b in per_slice})
    if 0.0 not in b_values or len(b_values) < 2:
        raise ValueError("Ax DWI must contain a b=0 baseline and at least one nonzero b-value.")
    if missing_b_locations and ( #allows for missing b-value from dicom but not b=0
        explicit_zero_locations
        or missing_b_locations != set(slice_locations)
        or any(len(images_by_slice[location][0.0]) != 1 for location in slice_locations)
    ):
        raise ValueError(
            "Some DWI images lack Diffusion b-Value; they can only be treated as "
            "b=0 when there is exactly one such image per slice and no explicit b=0 images."
        )

    #check each slice has the same b-values and repeat counts
    expected_b_values = set(b_values)
    replicate_counts = {}
    for location in slice_locations:
        per_slice = images_by_slice[location]
        if set(per_slice) != expected_b_values:
            raise ValueError("Every DWI slice must contain images for the same b-values.")
        for b_value in b_values:
            count = len(per_slice[b_value])
            if b_value in replicate_counts and replicate_counts[b_value] != count:
                raise ValueError(
                    f"Inconsistent number of images for b={b_value:g} across DWI slices."
                )
            replicate_counts[b_value] = count

    #ensures a 3D/4D array with >1 slice is used
    if len(slice_locations) < 2:
        raise ValueError("At least two DWI slices are required to create a 3D ADC map.")
    slice_spacing = np.diff(slice_locations)
    if not np.allclose(slice_spacing, np.median(slice_spacing), rtol=1e-3, atol=1e-3): #relative and absolute tolerance are 0.1% of the mean spacing
        raise ValueError("Ax DWI slice positions are not regularly spaced.")

    #fit ADC eqn
    signal_slices = []
    for location in slice_locations:
        mean_signals = [
            np.mean(images_by_slice[location][b_value], axis=0)
            for b_value in b_values
        ]
        signal_slices.append(np.stack(mean_signals, axis=-1))
    signal = np.stack(signal_slices, axis=2)
    adc = _fit_adc(signal, b_values)

    #set spatial info
    first_slice = baseline_datasets[slice_locations[0]]
    affine = dbdataset.affine(first_slice) #liunear transformation followed by translation
    if np.dot(affine[:3, 2], normal) < 0: #matrix multiplication of the first 3 rows and 2nd column of the affine matrix with normal matrix
        adc = adc[:, :, ::-1] #if the directions oppose reverse the order of the ADC slices along the third array axis.
        affine[:3, 2] *= -1 #reverse direction of affine third-axis vector
    affine[:3, 2] = normal * float(np.median(slice_spacing)) #set the vector up with the median voxel spacing

    #write volume and delete any exisiing duplicates
    adc_series = maps + ['ADC']
    db.delete(adc_series, not_exists_ok=True)
    db.write_volume((adc, affine), adc_series, verbose=0)
    print("Finished creating ADC map in native axial DWI space (units: mm^2/s).")

    positive_adc = adc[np.isfinite(adc) & (adc > 0)]
    if positive_adc.size == 0:
        raise ValueError("The ADC map contains no positive finite values to display.")

    n_slices = adc.shape[2]
    n_columns = 4
    n_rows = (n_slices + n_columns - 1) // n_columns

    def show_slice_grid(vmax, scale_label):
        fig, axes = plt.subplots(
            n_rows, n_columns,
            figsize=(4 * n_columns, 3.5 * n_rows),
            squeeze=False,
        )
        fig.suptitle(f"Axial ADC slices ({scale_label})")

        for i in range(n_slices):
            ax = axes.flat[i]
            image = ax.imshow(
                adc[:, :, i].T,
                cmap='gray',
                origin='lower',
                vmin=0,
                vmax=vmax,
            )
            ax.set_title(f"ADC - slice {i + 1}")
            ax.axis('off')
            fig.colorbar(image, ax=ax)

        for ax in axes.flat[n_slices:]:
            ax.axis('off')

        fig.tight_layout()
        plt.show()

    show_slice_grid(float(np.max(positive_adc)), "full intensity range")


def view_adc_notebook(maps):
    adc_vol = db.volume(maps + ['ADC'])
    positive_adc = adc_vol.values[
        np.isfinite(adc_vol.values) & (adc_vol.values > 0)
    ]
    if positive_adc.size == 0:
        raise ValueError("The ADC map contains no positive finite values to display.")

    contrast_max = float(np.max(positive_adc))
    voxel_spacing = np.linalg.norm(adc_vol.affine[:3, :3], axis=0)[::-1]
    viewer = napari.Viewer()
    viewer.add_image(
        adc_vol.values.T,
        name='ADC (mm^2/s)',
        scale=voxel_spacing,
        contrast_limits=(0, contrast_max),
        colormap='gray',
    )

    n_slices = adc_vol.values.shape[2]
    n_columns = 4
    n_rows = (n_slices + n_columns - 1) // n_columns
    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(4 * n_columns, 3.5 * n_rows),
        squeeze=False,
    )
    fig.suptitle("Axial ADC slices (full intensity range)")

    for slice_index in range(n_slices):
        ax = axes.flat[slice_index]
        slice_data = adc_vol.values[:, :, slice_index].T
        image = ax.imshow(
            slice_data,
            cmap='gray',
            origin='lower',
            vmin=0,
            vmax=contrast_max,
        )
        ax.set_title(f"ADC - slice {slice_index + 1}")
        ax.axis('off')
        fig.colorbar(image, ax=ax)

    for ax in axes.flat[n_slices:]:
        ax.axis('off')

    fig.tight_layout()
    plt.show()
    return viewer


def view_dwi_notebook(datapath):
    dwi_series = db.series(datapath, desc='Ax DWI')
    if len(dwi_series) != 1:
        raise ValueError(
            f"Expected exactly one series named 'Ax DWI'; found {len(dwi_series)}."
        )

    images_by_slice = defaultdict(lambda: defaultdict(list))
    orientation = None
    pixel_shape = None

    for filename in db.files(dwi_series[0]):
        ds = pydicom.dcmread(filename)
        image_orientation = np.asarray(ds.ImageOrientationPatient, dtype=float)
        if orientation is None:
            orientation = image_orientation
        elif not np.allclose(image_orientation, orientation, atol=1e-5):
            raise ValueError("Ax DWI images do not share a consistent orientation.")

        normal = np.cross(orientation[:3], orientation[3:])
        normal /= np.linalg.norm(normal)
        slice_location = round(
            float(np.dot(np.asarray(ds.ImagePositionPatient, dtype=float), normal)),
            3,
        )
        raw_b_value = getattr(ds, 'DiffusionBValue', None)
        b_value = 0.0 if raw_b_value is None else float(raw_b_value)

        image = dbdataset.pixel_data(ds)
        if image.ndim != 2:
            raise ValueError("Ax DWI images must contain single-frame 2D images.")
        if pixel_shape is None:
            pixel_shape = image.shape
        elif image.shape != pixel_shape:
            raise ValueError("Ax DWI images do not share a consistent matrix size.")
        images_by_slice[slice_location][b_value].append(image)

    if not images_by_slice:
        raise ValueError("The 'Ax DWI' series contains no images.")

    slice_locations = sorted(images_by_slice)
    b_values = sorted(
        {b_value for per_slice in images_by_slice.values() for b_value in per_slice}
    )
    expected_b_values = set(b_values)
    for location in slice_locations:
        if set(images_by_slice[location]) != expected_b_values:
            raise ValueError("Every DWI slice must contain images for the same b-values.")

    dwi_data = np.stack(
        [
            np.stack(
                [
                    np.mean(images_by_slice[location][b_value], axis=0)
                    for b_value in b_values
                ],
                axis=-1,
            )
            for location in slice_locations
        ],
        axis=2,
    )
    if len(b_values) == 1:
        dwi_data = dwi_data[..., 0]

    dwi_stack = np.asarray(dwi_data.T)
    if dwi_stack.ndim not in (3, 4):
        raise ValueError(
            f"Expected a 3D or 4D Ax DWI volume, got shape {dwi_stack.shape}."
        )

    viewer = napari.Viewer()
    viewer.add_image(dwi_stack, name='Ax DWI')
    return viewer


def adc_stats(maps):
    adc = db.volume(maps + ['ADC']).values
    valid = np.isfinite(adc) & (adc > 0)
    if not np.any(valid):#
        raise ValueError("The ADC map has no positive finite values.")
    print(f"Maximum ADC: {(np.max(adc[valid])):.5g} mm^2/s")
    print(f"Top 1% ADC Values: {np.percentile(adc[valid], 99):.5g} mm^2/s")
    print(f"Top 10% ADC Values: {np.percentile(adc[valid], 90):.5g}mm^2/s")
    print(f"Mean ADC Value: {np.percentile(adc[valid], 50):.5g} mm^2/s") #(ADC of rectal wall typically 0.0018-0.001405)
    print(f"Bottom 10% ADC Value: {np.percentile(adc[valid], 50):.5g} mm^2/s")
    print(f"Bottom 1% Value: {np.percentile(adc[valid], 50):.5g} mm^2/s")
    print(f"Minimum ADC: {(np.min(adc[valid])):.5g}  mm^2/s")