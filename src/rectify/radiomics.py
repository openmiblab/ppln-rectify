"""Plot radiomics data into histograms and tables
    Export as png and csv files"""

import numpy as np
import numpyradiomics as npr


def r1s0_hist(
    r1_vol,
    s0_vol,
    imagepath,
    maps,
    masks,
    s0_tumour_low_threshold=3000,
    s0_tumour_high_threshold=7000,
    tumour_roi=(slice(150, 250), slice(200, 300), slice(17, 35)),
    ht_roi=(slice(100, 400), slice(50, 450), slice(1, 50)),
): #plot, print and save histograms
    r1 = np.asarray(r1_vol.values)
    s0 = np.asarray(s0_vol.values)
    if r1.shape != s0.shape:
        raise ValueError(f"S0 shape {s0.shape} does not match R1 shape {r1.shape}.")

    s0_tumour_mask, s0_ht_mask = _build_s0_3d_masks(
        s0,
        s0_tumour_low_threshold,
        s0_tumour_high_threshold,
        tumour_roi,
        ht_roi,
    )
    r1_on_sb, s0_on_sb, total_mr_masks, sb_reference_vol = _total_mr_masks_in_sb_space(
        r1_vol, s0_vol, maps, masks
    )
    adc_vol = db.volume(maps + ['ADC'])
    adc_on_vfa = adc_vol.slice_like(s0_vol)
    adc_on_vfa_values = np.asarray(adc_on_vfa.values)
    if adc_on_vfa_values.shape != s0.shape:
        raise ValueError(
            f"Aligned ADC shape {adc_on_vfa_values.shape} does not match "
            f"VFA shape {s0.shape}."
        )
    if not np.allclose(adc_on_vfa.affine, s0_vol.affine):
        raise ValueError("Aligned ADC and VFA S0 have different affines.")

    adc_on_sb = adc_vol.slice_like(sb_reference_vol)
    adc_on_sb_values = np.asarray(adc_on_sb.values)
    sb_shape = np.asarray(sb_reference_vol.values).shape
    if adc_on_sb_values.shape != sb_shape:
        raise ValueError(
            f"Aligned ADC shape {adc_on_sb_values.shape} does not match "
            f"Sb shape {sb_shape}."
        )
    if not np.allclose(adc_on_sb.affine, sb_reference_vol.affine):
        raise ValueError("Aligned ADC and Sb have different affines.")

    histogram_regions = [
        (
            "Tumour",
            {"S0": s0, "R1": r1, "ADC": adc_on_vfa_values},
            s0_tumour_mask,
        ),
        (
            "Healthy Tissue",
            {"S0": s0, "R1": r1, "ADC": adc_on_vfa_values},
            s0_ht_mask,
        ),
    ]
    histogram_regions.extend(
        (
            mask_name,
            {"S0": s0_on_sb, "R1": r1_on_sb, "ADC": adc_on_sb_values},
            mask,
        )
        for mask_name, mask in total_mr_masks.items()
    )
    histogram_metrics = (
        ("S0", "S0 (Arbitrary Units)", 18000),
        ("R1", "R1 (/s)", 10),
        ("ADC", "ADC (mm^2/s)", None),
    )
    metric_colors = {"S0": "gold", "R1": "red", "ADC": "blue"}
    number_of_bins = 300

    def make_histogram_bins(values, max_value):
        if max_value is None:
            return np.histogram_bin_edges(values, bins=number_of_bins)

        lower_limit = min(0.0, float(np.min(values)))
        if max_value <= lower_limit:
            raise ValueError(
                f"Histogram maximum ({max_value}) must be greater than "
                f"the minimum data value ({lower_limit})."
            )
        return np.linspace(lower_limit, max_value, number_of_bins + 1)

    fig, axes = plt.subplots(
        len(histogram_regions), len(histogram_metrics),
        figsize=(18, 4 * len(histogram_regions)),
        squeeze=False,
    )
    for row, (region, metric_data, mask) in enumerate(histogram_regions):
        for column, (metric, units, max_value) in enumerate(histogram_metrics):
            ax = axes[row, column]
            image = metric_data[metric]
            valid_voxels = mask & np.isfinite(image)
            if metric == "ADC":
                valid_voxels &= image != 0
            values = image[valid_voxels]
            ax.set_title(f"{region} {metric}")
            ax.set_xlabel(units)
            ax.set_ylabel("Voxels")

            if values.size == 0:
                ax.text(
                    0.5, 0.5, "No finite voxels",
                    transform=ax.transAxes,
                    ha="center", va="center",
                )
                continue

            bins = make_histogram_bins(values, max_value)
            ax.hist(values, bins=bins, color=metric_colors[metric], alpha=0.75)
            stats_text = (
                f"Mean = {np.mean(values):.2f}\n"
                f"Median = {np.median(values):.2f}\n"
                f"1σ = {np.std(values):.2f}\n"
                f"Bottom 5% = {np.percentile(values, 5):.2f}\n"
                f"Bottom 10% = {np.percentile(values, 10):.2f}\n"
                f"Top 10% = {np.percentile(values, 90):.2f}\n"
                f"Top 5% = {np.percentile(values, 95):.2f}\n"
                f"Volume = {values.size:,} Voxels"
            )
            ax.text(
                0.98, 0.97, stats_text,
                transform=ax.transAxes,
                ha="right", va="top",
                fontsize=8,
                bbox={"facecolor": "white", "alpha": 0.85, "boxstyle": "round"},
            )
            if max_value is not None:
                ax.set_xlim(right=max_value)

    fig.tight_layout()
    histogram_path = os.path.join(imagepath, "rectify_histograms.png")
    fig.savefig(histogram_path)
    display(Image(filename=histogram_path))
    plt.close(fig)