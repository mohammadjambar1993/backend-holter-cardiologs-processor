##########################################################################
# -*- coding: utf-8 -*-
#  Upadate for Gen1.1: 21 May 2024, Arezoo
"""
in this function, the following post-process & conversion  
steps are done to prepare data for the export
 -------------------------
1- find the id of the Nan samples, fill nan samples using interpolation
2- Conversion of 24-bit ecg to mv
3- Sample padding and baseline removal filtering (0.5 HZ)
4- clipping
5- padding and lowpass filter before resampling
6- padding and notch filter
****  Remove the samples that are added to use overlap save method
7- Resampling from 320 Hz to 300 Hz
8- Remove Nan samples
9- conversion to 16-bit data

How to use the code:
from exportDataPreparation import prep_n_save_ECG_MHS
prep_save_ecg(ecg1,
            ecg2,
            ecg3,
            file_name,
            save_path,
            n_padd_start,
            n_padd_end
            )
"""
import os

import numpy as np
import pyedflib
import scipy.signal as sg
from pyedflib import EdfWriter

from environment import (
    SAMPLING_RATE_INPUT,
    SAMPLING_RATE_OUTPUT
)

# The option for HP filter:
# option = 0 --- 0.5  Hz High-pass filter
# option = 1 --- 0.05 Hz High-pass filter (default)
OPTION = 1


############# write specifics

######################


def save2edf(all_signals, file_name, fs, write_dir, units="mV"):

    channels = {
        "ecg1": all_signals[:, 0],
        "ecg2": all_signals[:, 1],
        "ecg3": all_signals[:, 2],
    }

    # Encode into EDF
    physical_range = 5  # -5..+5 should be more than enough range for the signal data after basic baseline removal
    save_dir = os.path.join(write_dir, file_name)
    writer = EdfWriter(save_dir, len(channels), file_type=pyedflib.FILETYPE_EDFPLUS)

    # Set channel labels
    channels_data = []
    for ch_idx, ch_name in enumerate(channels.keys()):
        writer.setLabel(ch_idx, ch_name)
        writer.setPhysicalDimension(ch_idx, units)
        writer.setPhysicalMaximum(ch_idx, physical_range)
        writer.setPhysicalMinimum(ch_idx, -physical_range)
        writer.setSamplefrequency(ch_idx, fs)

        channels_data.append(channels[ch_name])

    writer.writeSamples(channels_data)
    writer.close()


def apply_filter(data, bb, ab, filter_type="zp"):
    """
    Apply a filter to the input signal using specified coefficients.

    Parameters
    ----------
    bb : list
        Coefficients for the numerator of the filter.
    ab : list
        Coefficients for the denominator of the filter.
    data : np.array
        Input data to be filtered.
    filter_type : str
        Type of filter to apply:
        - 'zp': Zero-phase filter
        - 'f': Forward filter
        - 'b': Backward filter

    Returns
    -------
    out : np.array
        The filtered data.
    """
    assert data.shape[0] < data.shape[1]

    # This function applies the filter with coefficients of "ab"
    # and "bb" to the input signal of "data"

    if np.isnan(data).all():
        # if the whole data is missing, do not apply the filter
        out = data
    else:
        # Padding to add 5 samples to the beginning and end of the data
        n_padd = 5

        prev_data = np.repeat(data[:, 0][:, np.newaxis], n_padd, axis=1)
        nxt_data = np.repeat(data[:, -1][:, np.newaxis], n_padd, axis=1)
        data1 = np.hstack([prev_data, data, nxt_data])

        # Output_Signal = sg.lfilter(bb, ab, data1)
        # apply te zero phase filter to the signal
        filtered_sig = data1.copy()
        for ch in np.arange(data.shape[0]):
            if filter_type == "zp":
                filtered_sig[ch, :] = sg.filtfilt(bb, ab, data1[ch, :], padtype=None)
            elif filter_type == "f":
                filtered_sig[ch, :] = sg.lfilter(bb, ab, data1[ch, :])
            elif filter_type == "b":
                filtered_sig[ch, :] = sg.lfilter(bb, ab, data1[ch, ::-1])[::-1]

        # remove the added samples
        out = filtered_sig[:, n_padd:-n_padd]

    return out


def conversion_to_mv(ecg):
    """This function converts the ECG to mv.
    It assumes that there is no missing data in ECG signal
    Parameters:
    ---------
    ECG: 12-bit ecg signal samples

    Return:
    --------
    ECG mv: ECG sample converted to mv.
    """

    ecg_mv = (ecg / 100) * ((2 * 2.4) / 3.5)

    return ecg_mv


def linear_interp(inputs):
    """
    This function interpolate the missing values in the input that
    are currently filled with Nan. It also apply an extrapolation
    if the missing samples are in the beginning and end of the signals
    Parameters
    ----------
    input : np.array

    Returns
    -------
    out : np.array
        The interpplated data.
    inp_nans:

    inp_nans_id:

    """
    assert inputs.shape[0] < inputs.shape[1]
    output = inputs.copy()
    inp_nans_all = []
    inp_nans_id_all = []
    ch = 0
    for input in inputs:
        inp_nans = np.isnan(input)
        inp_nans_id = np.argwhere(inp_nans)[:, 0]
        non_nan_id1 = np.argwhere(~inp_nans)[:, 0]
        if np.size(non_nan_id1) > 0:
            non_nan_id11 = non_nan_id1.copy()
            if np.isnan(input[0]):
                input[0] = np.nanmean(
                    input[
                        non_nan_id11[0] : min(non_nan_id11[0] + 5 * SAMPLING_RATE_INPUT, np.size(input))
                    ]
                )
                non_nan_id11 = np.insert(non_nan_id11, 0, 0)
            if np.isnan(input[-1]):
                input[-1] = np.nanmean(
                    input[max(0, non_nan_id1[-1] - 5 * SAMPLING_RATE_INPUT) : non_nan_id1[-1]]
                )
                non_nan_id11 = np.insert(
                    non_nan_id11, np.size(non_nan_id11), (np.size(input) - 1)
                )
            out = input.copy()
            out[inp_nans_id] = np.interp(inp_nans_id, non_nan_id11, input[non_nan_id11])
        else:
            out = input.copy()
        output[ch, :] = out
        ch += 1
        inp_nans_all.append(inp_nans)
        inp_nans_id_all.append(inp_nans_id)

    return output, np.array(inp_nans_all)


def prep_ecg(appended_ecg, n_padd, frequency):
    """
    in this function, the following post-process
    & conversion steps are done to prepare data for 3rd party
    """
    assert appended_ecg.shape[0] < appended_ecg.shape[1]
    n_ch = appended_ecg.shape[0]

    ########### Step1: find the id of the Nan samples and fill them using interpolation
    interpolated_ecg, ecg_nans = linear_interp(appended_ecg)

    ############ Step2: Conversion of 24-bit or 12-bit ecg to mv
    ecg_mv = conversion_to_mv(interpolated_ecg)

    ############ Step3: Sample padding and baseline removal filtering
    if OPTION == 0:
        # 0.5 HZ
        bbh2, abh2 = sg.butter(2, 0.402 / 160, btype="highpass")
    elif OPTION == 1:
        # 0.03 Hz
        bbh2, abh2 = sg.butter(2, 0.03 / 160, btype="highpass")

    ecg_mv_br = apply_filter(ecg_mv, bbh2, abh2, "b")

    # ########### Step4 : clipping
    min_val = -30
    max_val = 30
    ecg_mv_br_clipped = np.clip(ecg_mv_br, min_val, max_val)

    ########### Step5 : padding and lowpass filter before resampling
    bbl1, abl1 = sg.butter(1, 83.5 / 160, btype="lowpass")
    ecg_mv_br_filt1 = apply_filter(ecg_mv_br_clipped, bbl1, abl1)

    # ########### Step6 : Notch filter
    Q = 10
    bb, ab = sg.iirnotch(frequency, Q, SAMPLING_RATE_INPUT)
    ecg_mv_br_filt2 = apply_filter(ecg_mv_br_filt1, bb, ab)

    # Remove the samples that are added because of filtering
    # from the previous and the next file
    l_sig = np.size(ecg_mv_br_filt2, 1)
    ecg_mv_br_filt = ecg_mv_br_filt2[:, n_padd : l_sig - n_padd]

    # Remove nan ids if it is not in the range of (N_padd_start,L_sig-N_padd_end)
    common_nans = np.sum(ecg_nans[:, n_padd : l_sig - n_padd], axis=0) == 3
    loc_common_nans = np.where(common_nans)[0]

    other_nan_locs_ecg1 = np.where(
        (ecg_nans[0, n_padd : l_sig - n_padd]) & (~common_nans)
    )[0]
    other_nan_locs_ecg2 = np.where(
        (ecg_nans[1, n_padd : l_sig - n_padd]) & (~common_nans)
    )[0]
    other_nan_locs_ecg3 = np.where(
        (ecg_nans[2, n_padd : l_sig - n_padd]) & (~common_nans)
    )[0]

    ########### Step7 : Resampling from 320 Hz to 300 Hz
    tot_time = (ecg_mv_br_filt.shape[1]) / SAMPLING_RATE_INPUT
    resamp_len = int(tot_time * SAMPLING_RATE_OUTPUT)

    ecg_resamp = np.zeros((n_ch, resamp_len))
    for ch in range(n_ch):
        ecg_resamp[ch, :] = np.interp(
            np.arange(resamp_len) / SAMPLING_RATE_OUTPUT,
            np.arange(ecg_mv_br_filt.shape[1]) / SAMPLING_RATE_INPUT,
            ecg_mv_br_filt[ch, :],
        )

    ######### Step8 : Remove Nan samples
    # modify Nan ids to be applicable to resampled signal
    loc_common_nans_new = np.round(loc_common_nans * SAMPLING_RATE_OUTPUT / SAMPLING_RATE_INPUT).astype(int)

    other_nan_locs_ecg1_new = np.round(other_nan_locs_ecg1 * SAMPLING_RATE_OUTPUT / SAMPLING_RATE_INPUT).astype(int)
    other_nan_locs_ecg2_new = np.round(other_nan_locs_ecg2 * SAMPLING_RATE_OUTPUT / SAMPLING_RATE_INPUT).astype(int)
    other_nan_locs_ecg3_new = np.round(other_nan_locs_ecg3 * SAMPLING_RATE_OUTPUT / SAMPLING_RATE_INPUT).astype(int)

    # clip the values more than ecg_resamp.shape[1]
    min_val = 0
    max_val = ecg_resamp.shape[1] - 1
    loc_common_nans_new = np.clip(loc_common_nans_new, min_val, max_val)
    other_nan_locs_ecg1_new = np.clip(other_nan_locs_ecg1_new, min_val, max_val)
    other_nan_locs_ecg2_new = np.clip(other_nan_locs_ecg2_new, min_val, max_val)
    other_nan_locs_ecg3_new = np.clip(other_nan_locs_ecg3_new, min_val, max_val)

    ############ Step9.5 : clipping to make sure that signals remain beyond 5-mv.
    # ECG_mV2 = ECG_mV2-np.mean(ECG_mV2)
    min_val = -5
    max_val = 5
    ecg_resamp_clipped = np.clip(ecg_resamp, min_val, max_val)

    gap_val = np.nan
    if len(loc_common_nans_new) != 0:
        ecg_resamp_clipped[0, loc_common_nans_new] = gap_val
        ecg_resamp_clipped[1, loc_common_nans_new] = gap_val
        ecg_resamp_clipped[2, loc_common_nans_new] = gap_val

    if len(other_nan_locs_ecg1_new) != 0:
        ecg_resamp_clipped[0, other_nan_locs_ecg1_new] = gap_val
    if len(other_nan_locs_ecg2_new) != 0:
        ecg_resamp_clipped[1, other_nan_locs_ecg2_new] = gap_val
    if len(other_nan_locs_ecg3_new) != 0:
        ecg_resamp_clipped[2, other_nan_locs_ecg3_new] = gap_val

    ########### Step10 : conversion to 16-bit data
    ecg_resamp = ecg_resamp_clipped.astype(np.float16)
    ecg_data = ecg_resamp.T

    return ecg_data
