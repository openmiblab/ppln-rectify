"""Motion correction for VFA and DCE Data"""

import numpy as np
import miblab
import dbdicom as db
import os
import dcmri as dc
import vreg
import mdreg


def vfa_motion_correction(data, maps):
    moco_series = maps + ['3D-VFA-MOCO'] #build destination series identifier for motion corrected vfa volume
    fit_series = maps + ['3D-VFA-MOCO-FIT'] #build destination series identifier for model-fitted volume
    db.delete(moco_series, not_exists_ok=True) #delete duplicates
    db.delete(fit_series, not_exists_ok=True)

    # Get data
    vfa_series = data + ['3D-VFA'] #adds 3D-VFA to the series along with the existing data
    vfa_vol = db.volume(vfa_series, 'FlipAngle')
    
    # Perform motion correction
    coreg, fit, transfo, pars = mdreg.fit( #coreg is the motion corrected volume, fit is the fitted volume, transfo is the transformation matrix/holds transformation, pars are the fitted parameters/holds model parameters
        vfa_vol.values, #supply image intensity array
        fit_image = {
            'func': mdreg.fit_spgr_vfa_lin, #provides linear spoiled gradient echo VFA fitting function
            'FA': vfa_vol.coords[0], #fa values associated with the volume's first coordinate dimension, data is merged in a single 4D array (flip angle, rows, columns, slices) so the first dimension fa
            'parallel': False, #disable parallel processing, removes image fitting from model
            'progress_bar': True,                          
        }, 
        fit_coreg = { #configure the coregistration method
            'package': 'ants',
            'type_of_transform': 'SyNOnly',
        }, 
        maxit = 5,  #stop at 5 iterations which should be fine but can be increased if needed, each additional iteration adds ~20 minutes     
        verbose = 2, #show progress update
    )

    # # Compute R1
    # tr_sec = db.unique('RepetitionTime', vfa_series)[0]/1000 
    # R1 = - np.log(pars[...,1]) / tr_sec

    # Save results to DICOM
    vol_coreg = vreg.volume(coreg, vfa_vol.affine, coords=vfa_vol.coords, dims=vfa_vol.dims) #wraps the corrected array with the original volume’s affine, coordinates, and dimensions
    vol_fit = vreg.volume(fit, vfa_vol.affine, coords=vfa_vol.coords, dims=vfa_vol.dims) #same for fitted array
    db.write_volume(vol_coreg, moco_series, ref=vfa_series) #write the wrapped volumes to their corresponding output series
    db.write_volume(vol_fit, fit_series, ref=vfa_series)


def dce_motion_correction(data, maps):

    moco_series = maps + ['3D-DCE-MOCO']
    db.delete(moco_series, not_exists_ok=True)

    # Get data
    dce_series = data + ['3D-DCE']
    dce_vol = db.volume(dce_series, 'AcquisitionTime')

    # OPTION 1: DO NOTHING
    db.write_volume(dce_vol, moco_series, ref=dce_series)

    # OPTION 2: MDREG - requires more optimization and evaluation on moving data.

    # aif_mask = db.volume(MASKS + ['input']).values
    # time = dce_vol.coords[0]/1000
    # time = time - time[0]
    # aif_signal = np.mean(dce_vol.values[aif_mask > 0, :], axis=0)

    # # Model fitting options
    # fit_pca = {
    #     'func': mdreg.fit_pca,
    #     'n_components': 8,
    # }
    # fit_2cm = {
    #     'func': mdreg.fit_2cm_lin,
    #     'time': time,
    #     'aif': aif_signal,
    #     'baseline': 1,
    #     'input_corr': True,
    # }
    # fit_deconv = {
    #     'func': mdreg.fit_deconvolution,
    #     'aif': aif_signal,
    #     'n0': 1,
    #     'tol': 0.2,
    # }

    # # Coregistration options
    # fit_ants = {
    #     'package': 'ants',
    #     'type_of_transform': 'SyNOnly',
    #     'parallel': False,
    #     'progress_bar': True,  
    # }
    # fit_skimage = {
    #     'package': 'skimage',
    #     'attachment': 10,
    #     'parallel': False,
    #     'progress_bar': True,  
    # }
    
    # # Perform motion correction
    # coreg, fit, _, _ = mdreg.fit(
    #     dce_vol.values, fit_image=fit_pca, fit_coreg=fit_skimage, 
    #     maxit = 5, verbose = 2,
    # )

    # # Save results to DICOM
    # vol_coreg = vreg.volume(coreg, dce_vol.affine, coords=dce_vol.coords, dims=dce_vol.dims)
    # vol_fit = vreg.volume(fit, dce_vol.affine, coords=dce_vol.coords, dims=dce_vol.dims)
    # db.write_volume(vol_coreg, MAPS + ['3D-DCE-MOCO'], ref=dce_series)
    # db.write_volume(vol_fit, MAPS + ['3D-DCE-MOCO-FIT'], ref=dce_series)

def moco(data, maps):
    vfa_motion_correction(data, maps)
    dce_motion_correction(data, maps)
    