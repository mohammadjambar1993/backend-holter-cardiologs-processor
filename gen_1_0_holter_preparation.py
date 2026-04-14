# -*- coding: utf-8 -*-
"""
@author: Arezoo
@date: 20 August 2024

This is the main body of MHS Holter Preparation code
"""
import os
import zlib
import numpy as np
import scipy.signal as sg

import gc

from export_data_preparation import save2edf

from environment import (
    LOGGER,
    SAMPLING_RATE_INPUT,
    SAMPLING_RATE_OUTPUT,
    HP_OPTION,
    MISSING_SAMPLES_THRESHOLD
)

NP_FORMAT = np.float16
GAP_VALUE = np.nan


##########################################################################


# from parseBackendData import parse_ECG_data
def pako_inflate(data):
    decompress = zlib.decompressobj(15)
    decompressed_data = decompress.decompress(data)
    decompressed_data += decompress.flush()
    return decompressed_data


def estimate_ecg_glob_lead_flag(l1, l2, l3, ts):
    """
    Accepts the three ECG channel lead flags and their timestamps in a list at
    13.33Hz and generates the global lead flag at 1Hz according to ble_protocol_v7.4.0.1
    Limitations
    -------
    1. This function samples the lead off data at 1Hz but the exact sample # that
    is taken in the FW to generate the global lead flag is unknown.
    2. This function does not attempt to align the ecg lead off data based on their
    timestamps.
    Therefore, consider this function to have the same logic as the ECG Global Lead Flag
    method in the FW but it is only an approximation to the FW
    Parameters
    ----------
    l1 : list()
        list of ECG CH1 lead off flags
    l2 : list()
        list of ECG CH2 lead off flags
    l3 : list()
        list of ECG CH3 lead off flags
    ts : list(list())
        list of the ECG cannel's timestamps
    Returns
    -------
    gl : np.array()
        list of global ECG lead flag
    gt : np.array()
        list of global ECG lead flag timestamp
    """
    ## Truncate Arrays
    t_ind = np.argmax([len(ts[0]), len(ts[1]), len(ts[2])])
    tx = ts[t_ind]
    l1, l2, l3, t = zip(*zip(l1, l2, l3, tx))
    l1 = np.array(l1, dtype=int)
    l2 = np.array(l2, dtype=int)
    l3 = np.array(l3, dtype=int)
    t = np.array(t)
    # Downsample from 13.33Hz to 1Hz
    l1_1hz = []
    l2_1hz = []
    l3_1hz = []
    gt = []
    lst1_index = [int(x) for x in np.round(np.arange(0, len(l1) - 1, 13.3333333333333))]
    for ind in lst1_index:
        l1_1hz.append(l1[ind])
        l2_1hz.append(l2[ind])
        l3_1hz.append(l3[ind])

        gt.append(t[ind])
    # Generate ECG Global Lead Flag
    count = 0
    prev = True
    gl = []
    for l1, l2, l3 in zip(l1_1hz, l2_1hz, l3_1hz):
        if l1 == 1 and l2 == 1 and l3 == 1:
            count += 1
        else:
            count -= 1
        if count > 5:
            count = 5
        elif count < 0:
            count = 0
        if 0 < count < 5:
            gl.append(prev)
        elif count >= 5:
            gl.append(True)
        elif count <= 0:
            gl.append(False)
        prev = gl[-1]
    gl = np.array(gl, dtype=int)
    gt = np.array(gt)
    return gl, gt


def parse_ecg_data(file):
    with open(file, "rb") as f:
        decoded = f.read()
    uncompressed = pako_inflate(decoded)
    result = [x for x in uncompressed]
    ECG = []
    ECG_Timestamp = []
    lead_state = []
    lead_state_n = []
    lead_state_p = []
    length = len(result)
    counter = 0
    i = 0
    while i < length:
        ECG.append(int.from_bytes(result[i: i + 3], "little"))
        i += 3
        counter += 1
        if counter == 24:
            ECG_Timestamp.append(int.from_bytes(result[i: i + 3], "little"))
            ############# lead status
            # Leadstate_n and Leadstate_p are if each electrode of the channel are in contact with skin or not.
            # Lead_state is a general flag that if the lead state of all the electrodes are on, it is on, otherwise it is off.
            # If lead_state be consistently off for 5 seconds, the firmware goes to lead-off state and stops sensing ECG.
            lead_state.append((result[i + 3]) & 1)
            lead_state_n.append((result[i + 3] >> 1) & 1)
            lead_state_p.append((result[i + 3] >> 2) & 1)
            #############
            i += 4
            counter = 0
    return ECG, ECG_Timestamp, lead_state, lead_state_n, lead_state_p


def apply_filter(data, bb, ab):
    # This function applies the filter with coefficients of "ab"
    # and "bb" to the input signal of "data"

    if np.sum(np.isnan(data)) == np.size(data):
        # if the whole data is missing, do not apply the filter
        output_signal1 = data
    else:
        # Padding to add 5 samples to the beginning and end of the data
        n_start = 5
        n_end = 5
        data1 = np.insert(data, np.size(data), (data[-1] * np.ones([1, n_end]))[0, :])
        data1 = np.insert(data1, 0, (data[0] * np.ones([1, n_start]))[0, :])

        # Output_Signal = sg.lfilter(bb, ab, data1)
        # apply te zero phase filter to the signal
        output_signal = sg.filtfilt(bb, ab, data1, padtype=None)

        # remove the added samples
        output_signal1 = output_signal[n_start:-n_end]

    return output_signal1


def prep_n_save(
        ECG1, ECG2, ECG3, file_name, save_path, N_padd_start, N_padd_end, option, merge_files
):
    #  in this function, the following post-process & conversion steps are done to prepare data for m-health
    #  -------------------------
    # 1- find the id of the Nan samples
    # 2- fill nan samples using interpolation
    # 3- Conversion of 24-bit ecg to mv
    # 4- Sample padding and baseline removal filtering (0.5 HZ)
    # 5- clipping
    # 6- padding and lowpass filter before resampling
    # 7- padding and notch filter
    # ****  Remove the samples that are added to use overlap save method
    # 8- Resampling from 320 Hz to 300 Hz
    # 9- Remove Nan samples
    # 10- conversion to 16-bit data

    ########### Step1: find the id of the Nan samples
    ECG1_nans = np.isnan(ECG1)
    ECG2_nans = np.isnan(ECG2)
    ECG3_nans = np.isnan(ECG3)

    ECG1_nans_id = np.argwhere(ECG1_nans)[:, 0]
    ECG2_nans_id = np.argwhere(ECG2_nans)[:, 0]
    ECG3_nans_id = np.argwhere(ECG3_nans)[:, 0]

    #############################################################################
    ########### Step2: fill nan samples using interpolation
    interpolated_ECG1 = ECG1.copy()
    # to handle extrapolation of the first and last samples
    non_nan_id1 = np.argwhere(~ECG1_nans)[:, 0]
    if np.size(non_nan_id1) > 0:
        ECG1[0] = ECG1[non_nan_id1[0]] if np.isnan(ECG1[0]) else ECG1[0]
        ECG1[-1] = ECG1[non_nan_id1[-1]] if np.isnan(ECG1[-1]) else ECG1[-1]
        interpolated_ECG1[ECG1_nans_id] = np.interp(
            (ECG1_nans_id), non_nan_id1, ECG1[non_nan_id1]
        )

    interpolated_ECG2 = ECG2.copy()
    non_nan_id2 = np.argwhere(~ECG2_nans)[:, 0]
    if np.size(non_nan_id2) > 0:
        ECG2[0] = ECG2[non_nan_id2[0]] if np.isnan(ECG2[0]) else ECG2[0]
        ECG2[-1] = ECG2[non_nan_id2[-1]] if np.isnan(ECG2[-1]) else ECG2[-1]
        interpolated_ECG2[ECG2_nans_id] = np.interp(
            (ECG2_nans_id), non_nan_id2, ECG2[non_nan_id2]
        )

    interpolated_ECG3 = ECG3.copy()
    non_nan_id3 = np.argwhere(~ECG3_nans)[:, 0]
    if np.size(non_nan_id3) > 0:
        ECG3[0] = ECG3[non_nan_id3[0]] if np.isnan(ECG3[0]) else ECG3[0]
        ECG3[-1] = ECG3[non_nan_id3[-1]] if np.isnan(ECG3[-1]) else ECG3[-1]
        interpolated_ECG3[ECG3_nans_id] = np.interp(
            (ECG3_nans_id), non_nan_id3, ECG3[non_nan_id3]
        )

    ############ Step3: Conversion of 24-bit ecg to mv
    ECG_mV1 = (interpolated_ECG1 / 12800000 - 0.5) * ((2 * 2.4) / 3.5) * 1000
    ECG_mV2 = (interpolated_ECG2 / 12800000 - 0.5) * ((2 * 2.4) / 3.5) * 1000
    ECG_mV3 = (interpolated_ECG3 / 12800000 - 0.5) * ((2 * 2.4) / 3.5) * 1000

    ############ Step4: Sample padding and baseline removal filtering (0.5 HZ)
    if option == 0:
        bbh2, abh2 = sg.butter(2, 0.402 / (SAMPLING_RATE_INPUT / 2), btype="highpass")
    else:
        bbh2, abh2 = sg.butter(2, 0.0402 / (SAMPLING_RATE_INPUT / 2), btype="highpass")

    ECG_mv_br1 = apply_filter(ECG_mV1, bbh2, abh2)
    ECG_mv_br2 = apply_filter(ECG_mV2, bbh2, abh2)
    ECG_mv_br3 = apply_filter(ECG_mV3, bbh2, abh2)

    # ########### Step5 : clipping
    # ECG_mV2 = ECG_mV2-np.mean(ECG_mV2)
    ECG_mv_br1[np.where(ECG_mv_br1 > 30)] = 30
    ECG_mv_br1[np.where(ECG_mv_br1 < -30)] = -30

    ECG_mv_br2[np.where(ECG_mv_br2 > 30)] = 30
    ECG_mv_br2[np.where(ECG_mv_br2 < -30)] = -30

    ECG_mv_br3[np.where(ECG_mv_br3 > 30)] = 30
    ECG_mv_br3[np.where(ECG_mv_br3 < -30)] = -30

    ########### Step6 : padding and lowpass filter before resampling
    bbl1, abl1 = sg.butter(1, 83.5 / 160, btype="lowpass")
    ECG_mv_br1_filt1 = apply_filter(ECG_mv_br1, bbl1, abl1)
    ECG_mv_br2_filt1 = apply_filter(ECG_mv_br2, bbl1, abl1)
    ECG_mv_br3_filt1 = apply_filter(ECG_mv_br3, bbl1, abl1)

    # ########### Step7 : Notch filter
    bb, ab = sg.iirnotch(60, 10, SAMPLING_RATE_INPUT)
    ECG_mv_br1_filt = apply_filter(ECG_mv_br1_filt1, bb, ab)
    ECG_mv_br2_filt = apply_filter(ECG_mv_br2_filt1, bb, ab)
    ECG_mv_br3_filt = apply_filter(ECG_mv_br3_filt1, bb, ab)

    ##############################################################################
    #      Remove the samples that are added because of filtering
    #      from the previous and the next file
    L_sig = np.size(ECG_mv_br1_filt)
    ECG_mv_br1_filt = ECG_mv_br1_filt[N_padd_start: L_sig - N_padd_end]
    ECG_mv_br2_filt = ECG_mv_br2_filt[N_padd_start: L_sig - N_padd_end]
    ECG_mv_br3_filt = ECG_mv_br3_filt[N_padd_start: L_sig - N_padd_end]

    #     Remove nan ids if it is not in the range of (N_padd_start,L_sig-N_padd_end)
    loc_common_nans = np.where(
        (
                ECG1_nans[N_padd_start: L_sig - N_padd_end]
                * ECG2_nans[N_padd_start: L_sig - N_padd_end]
                * ECG3_nans[N_padd_start: L_sig - N_padd_end]
        )
        == 1
    )[0]

    ECG1_nans_id = np.argwhere(ECG1_nans[N_padd_start: L_sig - N_padd_end])[:, 0]
    ECG2_nans_id = np.argwhere(ECG2_nans[N_padd_start: L_sig - N_padd_end])[:, 0]
    ECG3_nans_id = np.argwhere(ECG3_nans[N_padd_start: L_sig - N_padd_end])[:, 0]

    other_nan_locs_ECG1 = ECG1_nans_id[~np.in1d(ECG1_nans_id, loc_common_nans)]
    other_nan_locs_ECG2 = ECG2_nans_id[~np.in1d(ECG2_nans_id, loc_common_nans)]
    other_nan_locs_ECG3 = ECG3_nans_id[~np.in1d(ECG3_nans_id, loc_common_nans)]
    ##############################################################################

    ########### Step8 : Resampling from 320 Hz to 300 Hz
    tot_time = len(ECG_mv_br1_filt) / SAMPLING_RATE_INPUT
    resamp_len = int(tot_time * SAMPLING_RATE_OUTPUT)

    ECG_resamp1 = np.interp(np.arange(resamp_len) / SAMPLING_RATE_OUTPUT,
                            np.arange(len(ECG_mv_br1_filt)) / SAMPLING_RATE_INPUT, ECG_mv_br1_filt)
    ECG_resamp2 = np.interp(np.arange(resamp_len) / SAMPLING_RATE_OUTPUT,
                            np.arange(len(ECG_mv_br2_filt)) / SAMPLING_RATE_INPUT, ECG_mv_br2_filt)
    ECG_resamp3 = np.interp(np.arange(resamp_len) / SAMPLING_RATE_OUTPUT,
                            np.arange(len(ECG_mv_br3_filt)) / SAMPLING_RATE_INPUT, ECG_mv_br3_filt)

    ######### Step9 : Remove Nan samples
    # modify Nan ids to be applicable to resampled signal
    loc_common_nans_new = np.round(loc_common_nans * SAMPLING_RATE_OUTPUT / SAMPLING_RATE_INPUT).astype(int)
    other_nan_locs_ECG1_new = np.round(other_nan_locs_ECG1 * SAMPLING_RATE_OUTPUT / SAMPLING_RATE_INPUT).astype(int)
    other_nan_locs_ECG2_new = np.round(other_nan_locs_ECG2 * SAMPLING_RATE_OUTPUT / SAMPLING_RATE_INPUT).astype(int)
    other_nan_locs_ECG3_new = np.round(other_nan_locs_ECG3 * SAMPLING_RATE_OUTPUT / SAMPLING_RATE_INPUT).astype(int)

    loc_common_nans_new[np.where(loc_common_nans_new >= np.size(ECG_resamp1))] = np.size(ECG_resamp1) - 1
    other_nan_locs_ECG1_new[np.where(other_nan_locs_ECG1_new >= np.size(ECG_resamp1))] = np.size(ECG_resamp1) - 1
    other_nan_locs_ECG2_new[np.where(other_nan_locs_ECG2_new >= np.size(ECG_resamp2))] = np.size(ECG_resamp2) - 1
    other_nan_locs_ECG3_new[np.where(other_nan_locs_ECG3_new >= np.size(ECG_resamp3))] = np.size(ECG_resamp3) - 1

    ###################################
    # ########### Step9.5 : clipping to make sure that signals remain beyond 5-mv.

    ECG_resamp1 = np.clip(ECG_resamp1, -5, 5)
    ECG_resamp2 = np.clip(ECG_resamp2, -5, 5)
    ECG_resamp3 = np.clip(ECG_resamp3, -5, 5)

    if len(loc_common_nans_new) != 0:
        ECG_resamp1[loc_common_nans_new] = GAP_VALUE
        ECG_resamp2[loc_common_nans_new] = GAP_VALUE
        ECG_resamp3[loc_common_nans_new] = GAP_VALUE

    if len(other_nan_locs_ECG1_new) != 0:
        ECG_resamp1[other_nan_locs_ECG1_new] = GAP_VALUE
    if len(other_nan_locs_ECG2_new) != 0:
        ECG_resamp2[other_nan_locs_ECG2_new] = GAP_VALUE
    if len(other_nan_locs_ECG3_new) != 0:
        ECG_resamp3[other_nan_locs_ECG3_new] = GAP_VALUE

    ########### Step10 : conversion to 16-bit data
    ECG_resamp11 = ECG_resamp1.astype(NP_FORMAT)
    ECG_resamp21 = ECG_resamp2.astype(NP_FORMAT)
    ECG_resamp31 = ECG_resamp3.astype(NP_FORMAT)

    # ECG_data=ECG_data.T
    return np.stack((ECG_resamp11, ECG_resamp21, ECG_resamp31), axis=1)


##########################################################################
def get_modify_data_list(ch1_dir, ch2_dir, ch3_dir, save_path):
    """This function gets the input and output directory.
    Then, get the list of all ECG files per channel(ch1,ch2,ch3).
    after that it detects the stored packets and removed them from the lists
    paramaters
    ----------
    ch1_dir : directory from which the input data of channel1 is gotten
    ch2_dir : directory from which the input data of channel2 is gotten
    ch3_dir : directory from which the input data of channel3 is gotten
    save_path : directory in which the output data is stored

    return
    ---------
     list_ECG1_files : list of all live ECG files for channel 1
     list_ECG2_files : list of all live ECG files for channel 2
     list_ECG3_files : list of all live ECG files for channel 3
    """
    ############################################### save directory
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    ################################## get list of the files for channel 1, 2 and 3
    list_ecg1_files = os.listdir(ch1_dir)
    list_ecg2_files = os.listdir(ch2_dir)
    list_ecg3_files = os.listdir(ch3_dir)

    list_ecg1_files.sort(key=lambda x: int(x.split("-")[5]))
    list_ecg2_files.sort(key=lambda x: int(x.split("-")[5]))
    list_ecg3_files.sort(key=lambda x: int(x.split("-")[5]))
    ##################################
    # Get the list of all timestamps of the ECG files and store them in l1,l2,l3
    l1 = np.array(
        [int(list_ecg1_files[x].split("-")[5]) for x in range(len(list_ecg1_files))]
    )
    l2 = np.array(
        [int(list_ecg2_files[x].split("-")[5]) for x in range(len(list_ecg2_files))]
    )
    l3 = np.array(
        [int(list_ecg3_files[x].split("-")[5]) for x in range(len(list_ecg3_files))]
    )

    ################################################################### Sort the list of the files based on unix
    # find the last two unix
    last_two_unix, idx = np.unique(np.hstack([l1, l2, l3]), return_index=True)
    last_two_unix = last_two_unix[idx[-2:]]
    id_ff_last_files = np.zeros([2, 2])

    ################################################################### get the list of the podid
    idp1 = np.array(
        [(list_ecg1_files[x].split("-")[2]) for x in range(len(list_ecg1_files))]
    )
    idp2 = np.array(
        [(list_ecg2_files[x].split("-")[2]) for x in range(len(list_ecg2_files))]
    )
    idp3 = np.array(
        [(list_ecg3_files[x].split("-")[2]) for x in range(len(list_ecg3_files))]
    )

    # idp_all = np.unique(np.append(np.append(idp3,idp2),idp1))
    all_idp = np.hstack([idp1, idp2, idp3])
    idp_all = np.unique(all_idp)

    ################################################################### get the list of the garments
    idp1 = np.array(
        [(list_ecg1_files[x].split("-")[4]) for x in range(len(list_ecg1_files))]
    )
    idp2 = np.array(
        [(list_ecg2_files[x].split("-")[4]) for x in range(len(list_ecg2_files))]
    )
    idp3 = np.array(
        [(list_ecg3_files[x].split("-")[4]) for x in range(len(list_ecg3_files))]
    )

    # idp_all = np.unique(np.append(np.append(idp3,idp2),idp1))
    all_idp = np.hstack([idp1, idp2, idp3])
    idf_all = np.unique(all_idp)

    all_channel_list = []
    list_all_ts = []
    l11 = []
    l21 = []
    l31 = []
    n_l = 1
    file_dur_all = []
    file_exist_all = []
    pod_formfactor = []
    N_rem1 = []
    N_rem2 = []
    N_rem3 = []

    all_pod = "-".join(idp_all)
    all_garments = "-".join(idf_all)
    pod_formfactor.append([all_pod, all_garments])
    ############################## Make size of the files for all channel same if it is not
    list_tmp1 = list_ecg1_files
    list_tmp2 = list_ecg2_files
    list_tmp3 = list_ecg3_files
    l1_tmp = l1
    l2_tmp = l2
    l3_tmp = l3

    # Make the number of files same by filling empty if there are different number of files per 3 ECG channel,
    # Check if number of files are same and also unix timestamps are same
    id1 = []
    id2 = []
    id3 = []
    if len(list_tmp1) == len(list_tmp2) == len(list_tmp3) and (
            np.sum(l1_tmp - l2_tmp) == np.sum(l1_tmp - l3_tmp) == 0
    ):
        No_files = len(list_tmp1)
        list_all_data = l1_tmp
        file_exist = np.ones([3, No_files])
        file_dur = np.array(
            [[int(list_tmp1[x].split("-")[6]) for x in range(len(list_tmp1))]]
        )
    else:
        # generate a uniform list of all available data
        all_l = np.insert(np.insert(l1_tmp, 0, l2_tmp), 0, l3_tmp)
        list_all_data = np.sort(np.unique(all_l))
        No_files = len(list_all_data)
        file_exist = np.ones([3, No_files])
        file_dur = np.zeros([1, No_files])
        for j in range(No_files):
            if np.sum(list_all_data[j] == l1_tmp) == 0:
                # fill with zero if the file does not exist
                file_exist[0, j] = 0
                # Add zero to the location of the file which does not exist
                list_tmp1 = np.insert(list_tmp1, j, 0)
            else:
                file_dur[0, j] = int(list_tmp1[j].split("-")[6])
                # check if the distance to the previous file >5 min and file size < 20 sec
                if j > 0 and j < np.size(l1_tmp) - 1:
                    b = np.sum(file_exist[0, 0: max(0, j - 1)] == 0)
                    dist_prev_file1 = int(l1_tmp[j - b] - l1_tmp[j - 1 - b]) / 60000
                    dist_nxt = int(l1_tmp[j + 1 - b] - l1_tmp[j - b]) / 60000
                    if (
                            (file_dur[0, j] < 20000)
                            * (dist_prev_file1 > 5)
                            * (dist_nxt > 5)
                    ):
                        id1.append(j)
            if np.sum(list_all_data[j] == l2_tmp) == 0:
                # fill with zero if the file does not exist
                file_exist[1, j] = 0
                # Add zero to the location of the file which does not exist
                list_tmp2 = np.insert(list_tmp2, j, 0)
            else:
                file_dur[0, j] = int(list_tmp2[j].split("-")[6])
                # check if the distance to the previous file >5 min and file size < 20 sec
                if j > 0 and j < np.size(l2_tmp) - 1:
                    b = np.sum(file_exist[1, 0: max(0, j - 1)] == 0)
                    dist_prev_file2 = int(l2_tmp[j - b] - l2_tmp[j - 1 - b]) / 60000
                    dist_nxt = int(l2_tmp[j + 1 - b] - l2_tmp[j - b]) / 60000
                    if (
                            (file_dur[0, j] < 20000)
                            * (dist_prev_file2 > 5)
                            * (dist_nxt > 5)
                    ):
                        id2.append(j)
            if np.sum(list_all_data[j] == l3_tmp) == 0:
                # fill with zero if the file does not exist
                file_exist[2, j] = 0
                # Add zero to the location of the file which does not exist
                list_tmp3 = np.insert(list_tmp3, j, 0)
            else:
                file_dur[0, j] = int(list_tmp3[j].split("-")[6])
                # check if the distance to the previous file >5 min and file size < 20 sec
                if j > 0 and j < np.size(l3_tmp) - 1:
                    b = np.sum(file_exist[2, 0: max(0, j - 1)] == 0)
                    dist_prev_file3 = int(l3_tmp[j - b] - l3_tmp[j - 1 - b]) / 60000
                    dist_nxt = int(l3_tmp[j + 1 - b] - l3_tmp[j - b]) / 60000
                    if (
                            (file_dur[0, j] < 20000)
                            * (dist_prev_file3 > 5)
                            * (dist_nxt > 5)
                    ):
                        id3.append(j)

    #################################################################
    list_tmp = np.vstack([list_tmp1, list_tmp2, list_tmp3])

    all_channel_list.append(list_tmp)

    l11.append(l1_tmp)
    l21.append(l2_tmp)
    l31.append(l3_tmp)

    list_all_ts.append(list_all_data)

    N_rem1.append(id1)
    N_rem2.append(id2)
    N_rem3.append(id3)

    file_exist_all.append(file_exist)
    file_dur_all.append(file_dur)

    id_unix0 = np.where(last_two_unix[0] == list_all_ts[-1])[0]
    if np.size(id_unix0) > 0:
        id_ff_last_files[0, 0] = 0
        id_ff_last_files[0, 1] = id_unix0[0]

    # There is a special corner case in which there is only one ECG file !!!
    if No_files == 1:
        id_ff_last_files[1, 0] = id_ff_last_files[0, 0]
        id_ff_last_files[1, 1] = id_ff_last_files[0, 1]
    else:
        id_unix1 = np.where(last_two_unix[1] == list_all_ts[-1])[0]
        if np.size(id_unix1) > 0:
            id_ff_last_files[1, 0] = 0
            id_ff_last_files[1, 1] = id_unix1[0]

    return (
        list_all_ts,
        all_channel_list,
        l11,
        l21,
        l31,
        n_l,
        pod_formfactor,
        N_rem1,
        N_rem2,
        N_rem3,
        file_dur_all,
        file_exist_all,
        id_ff_last_files,
    )


def replace_zero_nan(ECG1):
    Len_ecg = np.size(ECG1)
    ECG11 = (np.ones([Len_ecg, 1]) * np.nan)[:, 0]
    ix1 = np.where(ECG1 != 0)[0]
    ECG11[ix1] = ECG1[ix1]
    ix2 = np.where(ECG1 == 0)[0]
    return ECG11, ix2


def get_ECG_TS_file(
        ecgFile_directory,
        list_ECG1_files,
        iList,
        ECG1_cur,
        Timestamp1_cur,
        zero_id_curr,
        lead_state_current,
        file_dur,
        file_exist,
        fs,
):
    if iList == 0:
        if file_exist[iList] == 1:
            file = str(ecgFile_directory) + "/" + str(list_ECG1_files[iList])
            (
                ECG1_cur,
                Timestamp1_cur,
                lead_state_current,
                lead_state_n0,
                lead_state_p0,
            ) = parse_ecg_data(file)
            Timestamp1_cur = np.array(Timestamp1_cur)
            ECG1_cur = np.array(ECG1_cur)
            ECG1_cur, zero_id_curr = replace_zero_nan(ECG1_cur)
            # print('Current file: ' + file)
        else:
            zero_id_curr = np.arange(file_dur[0, iList] * fs / 1000)
            ECG1_cur = []
            Timestamp1_cur = []
            # Lead_state is a general flag that if the lead state of all the electrodes are on, it is on, otherwise it is off.
            # If lead_state be consistently off for 5 seconds, the firmware goes to lead-off state and stops sensing ECG.
            lead_state_current = [1]

    if iList < (np.size(list_ECG1_files) - 1) and file_exist[iList + 1] != 0:
        file = str(ecgFile_directory) + "/" + str(list_ECG1_files[iList + 1])
        ECG1_nxt, ECG_Timestamp1_nxt, lead_state_nxt, lead_state_n1, lead_state_p1 = (
            parse_ecg_data(file)
        )
        ECG1_nxt = np.array(ECG1_nxt)
        ECG_Timestamp1_nxt = np.array(ECG_Timestamp1_nxt)
        ECG1_nxt, zero_id_nxt = replace_zero_nan(ECG1_nxt)
        # print('Next file: ' + file)

    else:
        if iList < (np.size(list_ECG1_files) - 1):
            zero_id_nxt = np.arange(file_dur[0, iList] * fs / 1000)
        else:
            zero_id_nxt = []
        ECG1_nxt = []
        ECG_Timestamp1_nxt = []
        lead_state_nxt = [1]

    return (
        ECG1_cur,
        Timestamp1_cur,
        ECG1_nxt,
        ECG_Timestamp1_nxt,
        zero_id_curr,
        zero_id_nxt,
        lead_state_current,
        lead_state_nxt,
    )


# def write_log_line(Line_txt, save_path, filename):
#     directory = os.path.join(save_path, filename)
#     file1 = open(directory, "a")
#     # file1 = open(save_path+"/"+ filename,'a')
#     file1.write("\n")
#     file1.writelines("\n".join(Line_txt))
#     file1.close()


def gap_computation_unix(id_list, Thr, file_exist, file_dur, list_all_data):
    id_start, id_end = id_list
    # If the first file, current file or the previous file is missed, set a high value as missing to the previous file
    # otherwise compute the accurate missing to the previous file
    # If the current file or the next file is missed, set a high value as missing to the next file
    # otherwise compute the accurate missing to the next file
    if (
            (id_start == id_end == 0)
            or file_exist[id_start] == 0
            or id_start > np.size(file_exist) - 2
            or file_exist[id_end] == 0
    ):
        missing_duration = 2 * Thr
    else:
        missing_duration = max(
            0,
            (list_all_data[id_end] - list_all_data[id_start] - file_dur[id_end]) / 1000,
        )

    return missing_duration


def gap_computation_pod(
        iList_id,
        previous_last_pod_counter,
        current_first_pod_counter,
        list_all_data,
        file_dur,
        save_path=None,
):
    id_start, id_end = iList_id
    Threshold = 1800 * 1000
    if id_start >= 0 and (list_all_data[id_end] - list_all_data[id_start]) < Threshold:

        if previous_last_pod_counter < current_first_pod_counter:
            gap_duration = current_first_pod_counter - previous_last_pod_counter
            ## As 75 ms means no gap, we subtract 75 from the samples and gap duration correction
            gap_duration = max(0, gap_duration - 75) * 75 / 74.5
        else:
            # differentiate sudden/intentional pod reset from overflow:
            # check if a pod counter reset/overflow occurs between these two files:
            gap_pod = (
                    (current_first_pod_counter + (2 ** 24 - previous_last_pod_counter))
                    * 75
                    / 74.5
            )
            gap_unix = (
                    list_all_data[id_end] - list_all_data[id_start] - file_dur[0, id_end]
            )
            if np.abs(gap_pod - gap_unix) < 30000:
                # it is an overflow
                gap_duration = current_first_pod_counter + (
                        2 ** 24 - previous_last_pod_counter
                )
                ## As 75 ms means no gap, we subtract 75 from the samples and gap duration correction
                gap_duration = max(0, gap_duration - 75) * 75 / 74.5
            else:
                gap_duration = min(gap_unix, Threshold)
                # if gap_duration > 0 and not (save_path is None):
                #     # Add the reset case to the log file
                #     Line_txt = [
                #         "Warning: A pod reset happened:",
                #         "File Name: " + str(list_all_data[id_start]),
                #         "File Name: " + str(list_all_data[id_end]),
                #     ]
                #     write_log_line(Line_txt, save_path, "Log_file.txt")
    else:
        gap_duration = Threshold  # half an hour
    return gap_duration


def check_displacement_nxt_file(
        ch,
        ch0_dir,
        list_ECG_ch,
        list_ts_ch,
        iList,
        file_dur,
        file_exist,
        discon_val,
        ECG_Timestamp01,
        ECG01_nxt,
        ECG_Timestamp01_nxt,
        fs,
        previous_last_pod_counter,
):
    # CHECK THE POSSIBILITY OF FILE DISPLACEMENT
    is_stored_nxt = np.remainder(list_ts_ch[iList + 1], 1000) == 0
    is_live_current = np.remainder(list_ts_ch[iList], 1000) > 0

    is_stored_current = np.remainder(list_ts_ch[iList], 1000) == 0
    is_live_nxt = np.remainder(list_ts_ch[iList + 1], 1000) > 0

    displacement_cond = 0
    if is_live_current * is_stored_nxt > 0 or is_stored_current * is_live_nxt:
        # load the next file
        lead_state_nxt = 1
        zero_id_nxt11 = []
        (
            ECG11,
            ECG_Timestamp11,
            ECG11_nxt,
            ECG_Timestamp11_nxt,
            zero_id_curr11,
            zero_id_nxt11,
            lead_off_current,
            lead_off_nxt,
        ) = get_ECG_TS_file(
            ch0_dir,
            list_ECG_ch,
            iList + 1,
            ECG01_nxt,
            ECG_Timestamp01_nxt,
            zero_id_nxt11,
            lead_state_nxt,
            file_dur,
            file_exist[ch, :],
            fs,
        )

        # check if there is a displacement
        if iList > 0:
            displacement_cond = (
                    previous_last_pod_counter
                    < ECG_Timestamp11_nxt[0]
                    < ECG_Timestamp11_nxt[-1]
                    < ECG_Timestamp11[0]
                    < ECG_Timestamp11[-1]
            )
        else:
            displacement_cond = (
                    ECG_Timestamp11_nxt[0]
                    < ECG_Timestamp11_nxt[-1]
                    < ECG_Timestamp11[0]
                    < ECG_Timestamp11[-1]
            )
        if displacement_cond:
            discon_val = ECG_Timestamp11_nxt[0] - ECG_Timestamp01[-1]

    return discon_val, displacement_cond


def expand_seg_dur(previous_data_ch1, N_padd):
    Nr = np.floor(N_padd / np.size(previous_data_ch1))
    seg1 = np.expand_dims(previous_data_ch1, 0)
    seg = np.repeat(seg1, Nr, axis=0).reshape(1, int(Nr * np.size(previous_data_ch1)))
    # import matplotlib.pyplot as plt
    # plt.figure()
    # plt.plot(seg[0, :])
    # plt.plot(previous_data_ch1, 'r')
    # plt.show()
    # x = 1
    return seg[0, :]


def generate_empty_samples(diff_to_previous_samples):
    return np.full((diff_to_previous_samples, 3), [np.nan, np.nan, np.nan], NP_FORMAT)


def main_holter_process(ecgdata_directory, user_id, start_time=None, end_time=None):
    save_path = os.path.join(ecgdata_directory, "output")
    filename = f"myant-ecg-{user_id}-{start_time}"
    print(f'ECG filename = {filename}')

    ########  directory for the files of ch1,2,3
    ch1_dir = os.path.join(ecgdata_directory, "ch_1")
    ch2_dir = os.path.join(ecgdata_directory, "ch_2")
    ch3_dir = os.path.join(ecgdata_directory, "ch_3")

    # The data is devided into batches and batches of data are passed to Holter preparation code
    # instead of the whole data. In order to keep the continuouty of the data, two extra files are added
    # in the begining andend of the data list that are used to keep the produced outputs continous.
    # the information of this data, is passed to code, as below:

    # ""previous_available"" indicates the availability of the previous files. It can be 0 or 1. As for
    # the first batch the previous files are not available, it is zero, otherwise it is one.
    previous_available = 0
    # ""next_available"" indicates the availability of the next files. It can be 0 or 1. As for
    # the last batch the next two files are not available, it is zero, otherwise it is one.
    next_available = 0

    ###########################################################################
    #                         Main process steps
    ###########################################################################

    ############################################### get the modified list of data
    # Modification is removing stored packets from the list
    (
        list_all_ts,
        all_channel_list,
        l11,
        l21,
        l31,
        n_f,
        pod_formfactor,
        N_rem1,
        N_rem2,
        N_rem3,
        file_dur_all,
        all_file_exist,
        id_ff_last_files,
    ) = get_modify_data_list(ch1_dir, ch2_dir, ch3_dir, save_path)

    # per pod id and form-factor, prepare the ECG files for the Holter
    all_signals = np.empty((0, 3), dtype=NP_FORMAT)
    count = 0
    for ff in range(n_f):
        list_ECG1_files = all_channel_list[ff][0, :]
        list_ECG2_files = all_channel_list[ff][1, :]
        list_ECG3_files = all_channel_list[ff][2, :]
        l1 = l11[ff]
        l2 = l21[ff]
        l3 = l31[ff]
        file_exist = all_file_exist[ff]
        file_dur = file_dur_all[ff]

        list_all_data = list_all_ts[ff]
        No_files = len(list_all_data)

        # Make the template name to store ECG files later. The fixed parts of the file names are set here.
        id = np.where(file_exist[0, :] == 1)[0][0]

        missing_ch1 = 0
        missing_ch2 = 0
        missing_ch3 = 0
        missing_files = 0
        lead_status = []

        ############################################### Main process
        # Load data
        # prepare and store
        ECG1_nxt = []
        ECG_Timestamp1_nxt = []
        ECG2_nxt = []
        ECG_Timestamp2_nxt = []
        ECG3_nxt = []
        ECG_Timestamp3_nxt = []

        zero_id_nxt1 = []
        zero_id_nxt2 = []
        zero_id_nxt3 = []
        lead_state_nxt1 = 1
        lead_state_nxt2 = 1
        lead_state_nxt3 = 1

        iList = 0
        x = 0

        all_gap_prev = []
        while iList < No_files:
            if iList % 1000 == 0:
                LOGGER.info(f"{iList} files are processed successfully")

            # condition extra ECG files
            cond_first_extra_file = (iList == 0) * (previous_available) * (ff == 0)
            cond_last_extra_files = (
                    (iList == id_ff_last_files[0][1])
                    * (next_available)
                    * (ff == id_ff_last_files[0][0])
            )
            cond_before_last_extra_files = (
                    (iList == id_ff_last_files[1][1])
                    * (next_available)
                    * (ff == id_ff_last_files[1][0])
            )
            extra_file_condition = (
                    cond_first_extra_file
                    or cond_last_extra_files
                    or cond_before_last_extra_files
            )
            # using for accurate missing data computation
            cond_next_last_extra_files = (
                    (iList == id_ff_last_files[0][1] - 1)
                    * (next_available)
                    * (ff == id_ff_last_files[0][0])
            )
            cond_next_before_last_extra_files = (
                    (iList == id_ff_last_files[1][1] - 1)
                    * (next_available)
                    * (ff == id_ff_last_files[1][0])
            )

            if iList == 0:
                previous_last_pod_counter = None

            #################################################### 24 Mar 2023
            # This part is added to handle a corner case in which the unix timestamp of the 1st stored ECG file is less
            # than the unix timestamp of the previous live ECG file.
            # Also, duplicated files would be detected and removed
            # load two successive ECG files (Add the consideration of not having one file in one channel!)
            discon_val = 0
            if iList < No_files - 1:
                # select a channel in which two successive ECG files are available, unless this condition is not
                # required to be checked.
                # Keep the information for the selected channel.
                ch = np.where(file_exist[:, iList] * file_exist[:, iList + 1] == 1)[0][
                    0
                ]
                list_ts_ch = [l1, l2, l3][ch]
                ch0_dir = [ch1_dir, ch2_dir, ch3_dir][ch]
                list_ECG_ch = [list_ECG1_files, list_ECG2_files, list_ECG3_files][ch]
                ECG0_nxt = [ECG1_nxt, ECG2_nxt, ECG3_nxt][ch]
                ECG_Timestamp0_nxt = [
                    ECG_Timestamp1_nxt,
                    ECG_Timestamp2_nxt,
                    ECG_Timestamp3_nxt,
                ][ch]
                lead_state_nxt0 = [lead_state_nxt1, lead_state_nxt2, lead_state_nxt3][
                    ch
                ]
                zero_id_nxt0 = [zero_id_nxt1, zero_id_nxt2, zero_id_nxt3][ch]

                # load data for the selected channel
                (
                    ECG01,
                    ECG_Timestamp01,
                    ECG01_nxt,
                    ECG_Timestamp01_nxt,
                    zero_id_curr01,
                    zero_id_nxt01,
                    lead_state_current01,
                    lead_state_nxt01,
                ) = get_ECG_TS_file(
                    ch0_dir,
                    list_ECG_ch,
                    iList,
                    ECG0_nxt,
                    ECG_Timestamp0_nxt,
                    zero_id_nxt0,
                    lead_state_nxt0,
                    file_dur,
                    file_exist[ch, :],
                    SAMPLING_RATE_INPUT,
                )

                # update discon_val
                discon_val = ECG_Timestamp01_nxt[0] - ECG_Timestamp01[-1]

                if iList < No_files - 2:
                    # if there is any change from live to stored or stored to live between next and (next+1) file, then
                    # parse (next+1) file. Check for the displacement between the next file and (next + 1) file and
                    # change the order of the files if there is any displacement
                    discon_val, displacement_cond = check_displacement_nxt_file(
                        ch,
                        ch0_dir,
                        list_ECG_ch,
                        list_all_ts[ff],
                        iList,
                        file_dur,
                        file_exist,
                        discon_val,
                        ECG_Timestamp01,
                        ECG01_nxt,
                        ECG_Timestamp01_nxt,
                        SAMPLING_RATE_INPUT,
                        previous_last_pod_counter,
                    )
                else:
                    displacement_cond = 0
                # apply displacement if detected
                if displacement_cond:
                    # Add the file to the log file
                    # Line_txt = [
                    #     "Error: File displacement:",
                    #     "File Name: " + str(list_ECG_ch[iList + 1]),
                    #     "File Name: " + str(list_ECG_ch[iList + 2]),
                    # ]
                    # write_log_line(Line_txt, save_path, "Log_file.txt")

                    # change the order of these two files in all the required variables for all 3 channels
                    temp_val1, temp_val2, temp_val3, temp_val4 = (
                        list_ECG1_files[iList + 1],
                        list_ECG2_files[iList + 1],
                        list_ECG3_files[iList + 1],
                        list_all_data[iList + 1],
                    )
                    list_ECG1_files[iList + 1] = list_ECG1_files[iList + 2]
                    list_ECG2_files[iList + 1] = list_ECG2_files[iList + 2]
                    list_ECG3_files[iList + 1] = list_ECG3_files[iList + 2]
                    list_all_data[iList + 1] = list_all_data[iList + 2]
                    (
                        list_ECG1_files[iList + 2],
                        list_ECG2_files[iList + 2],
                        list_ECG3_files[iList + 2],
                        list_all_data[iList + 2],
                    ) = (temp_val1, temp_val2, temp_val3, temp_val4)

                    sb1 = int(np.sum(file_exist[0, 0:iList] == 0))
                    sb2 = int(np.sum(file_exist[1, 0:iList] == 0))
                    sb3 = int(np.sum(file_exist[2, 0:iList] == 0))

                    temp_val1, temp_val2, temp_val3 = (
                        l1[iList + 1 - sb1],
                        l2[iList + 1 - sb1],
                        l3[iList + 1 - sb1],
                    )
                    l1[iList + 1 - sb1] = l1[iList + 2 - sb1]
                    l2[iList + 1 - sb2] = l2[iList + 2 - sb2]
                    l3[iList + 1 - sb3] = l3[iList + 2 - sb3]
                    l1[iList + 2 - sb1], l2[iList + 2 - sb2], l3[iList + 2 - sb3] = (
                        temp_val1,
                        temp_val2,
                        temp_val3,
                    )

                    tmp1 = file_dur[0, iList + 1]
                    tmp2 = file_exist[:, iList + 1]
                    file_dur[0, iList + 1] = file_dur[0, iList + 2]
                    file_dur[0, iList + 2] = tmp1
                    file_exist[:, iList + 1] = file_exist[:, iList + 2]
                    file_exist[:, iList + 2] = tmp2

                ### CHECK THE POSSIBILITY OF FILE OVERLAP/POD_RESET
                # If the current first pod counter < the previous first pod counter
                if discon_val <= 0:
                    # Val = (2^24-the previous max pod counter + current first pod counter) compared with (diff unix- file duration) around 10 second
                    # check if it is an overflow point using the following rule: val < 10sec
                    sb = int(np.sum(file_exist[ch, 0:iList] == 0))
                    gap_pod = (
                            (2 ** 24 - ECG_Timestamp01[-1] + ECG_Timestamp01_nxt[0])
                            * 75
                            / 74500
                    )
                    gap_unix = (
                                       list_ts_ch[iList - sb + 1]
                                       - list_ts_ch[iList - sb]
                                       - file_dur[0, iList + 1]
                               ) / 1000

                    # print(ECG_Timestamp01[0] , ECG_Timestamp01_nxt[0],ECG_Timestamp01[-1] , ECG_Timestamp01_nxt[-1])
                    is_overflow = np.abs(gap_pod - gap_unix) < 30
                    if (
                            is_overflow == 0
                            and iList < No_files - 2
                            and np.abs(list_all_data[iList + 1] - list_all_data[iList])
                            < 4 * 3600 * 1000
                    ):  # and ((list_ts_ch[iList+1]-list_ts_ch[iList]))< 10*60*1000:
                        # it is not an overflow
                        # Strategy: removing the file if there is overlap between successive ECG files
                        # ignore if there is any pod reset. In the pod reset case, it is not correct to use the pod
                        # counter in order to compute the offset(gap) between ECG file.
                        is_overlap = 0
                        if iList < No_files - 2:
                            # In order to detect if there is any overlap or pod reset, the next file is also parsed and the
                            # fist pod counter of the (next+1) file would be compared with the last pod counter of the
                            # current file
                            (
                                ECG11,
                                ECG_Timestamp11,
                                ECG01_nxt1,
                                ECG_Timestamp01_nxt1,
                                zero_id_curr01,
                                zero_id_nxt01,
                                lead_state_current1,
                                lead_state_nxt1,
                            ) = get_ECG_TS_file(
                                ch0_dir,
                                list_ECG_ch,
                                iList + 1,
                                ECG01_nxt,
                                ECG_Timestamp01_nxt,
                                zero_id_nxt01,
                                lead_state_nxt01,
                                file_dur,
                                file_exist[ch, :],
                                SAMPLING_RATE_INPUT,
                            )
                            is_overlap = 1 - (
                                    ECG_Timestamp01[-1] > ECG_Timestamp01_nxt1[0]
                            )

                        if is_overlap:

                            No_files = No_files - 1
                            #############
                            if ff == id_ff_last_files[0][0]:
                                id_ff_last_files[0][1] = id_ff_last_files[0][1] - 1
                            if ff == id_ff_last_files[1][0]:
                                id_ff_last_files[1][1] = id_ff_last_files[1][1] - 1
                            ###############
                            cond_last_extra_files = (
                                    (iList == id_ff_last_files[0][1])
                                    * (next_available)
                                    * (ff == id_ff_last_files[0][0])
                            )
                            cond_before_last_extra_files = (
                                    (iList == id_ff_last_files[1][1])
                                    * (next_available)
                                    * (ff == id_ff_last_files[1][0])
                            )
                            if cond_first_extra_file or not (
                                    cond_last_extra_files or cond_before_last_extra_files
                            ):
                                # # Add the file name to the log file
                                # Line_txt = [
                                #     "Error: overlap between file:",
                                #     "File Name: " + (list_ECG_ch[iList]),
                                #     "File Name: " + (list_ECG_ch[iList + 1]),
                                # ]
                                # write_log_line(Line_txt, save_path, "Log_file.txt")
                                # # print(l1[iList + 1 - sb])
                                pass
                            elif cond_last_extra_files or cond_before_last_extra_files:
                                x = x + 1

                            # If there is an overlap between ECG file, it should be removed from the list of the ECG files.
                            # pod_min.append(ECG_Timestamp01_nxt[0])
                            # pod_max.append(ECG_Timestamp01_nxt[-1])

                            list_ECG1_files = np.delete(list_ECG1_files, iList + 1)
                            list_ECG2_files = np.delete(list_ECG2_files, iList + 1)
                            list_ECG3_files = np.delete(list_ECG3_files, iList + 1)

                            list_all_data = np.delete(list_all_data, iList + 1)
                            list_ECG_ch = np.delete(list_ECG_ch, iList + 1)
                            list_ts_ch = np.delete(list_ts_ch, iList + 1)

                            sb1 = int(np.sum(file_exist[0, 0:iList] == 0))
                            sb2 = int(np.sum(file_exist[1, 0:iList] == 0))
                            sb3 = int(np.sum(file_exist[2, 0:iList] == 0))

                            l1 = np.delete(l1, iList + 1 - sb1)
                            l2 = np.delete(l2, iList + 1 - sb2)
                            l3 = np.delete(l3, iList + 1 - sb3)

                            file_dur = np.delete(file_dur, iList + 1, axis=1)
                            file_exist = np.delete(file_exist, iList + 1, axis=1)
                            # print(l1[ iList - sb1], l1[ iList + 1 - sb1])
                            # print(l2[ iList - sb2], l2[ iList + 1 - sb2])
                            # print(l3[ iList - sb3], l3[ iList + 1 - sb3])
                            # CHeck if the next file is also a duplicated ECG file, by computing discon_val and is_reset
                            (
                                ECG01,
                                ECG_Timestamp01,
                                ECG01_nxt,
                                ECG_Timestamp01_nxt,
                                zero_id_curr01,
                                zero_id_nxt01,
                                lead_state_current,
                                lead_state_nxt,
                            ) = get_ECG_TS_file(
                                ch0_dir,
                                list_ECG_ch,
                                iList,
                                ECG01,
                                ECG_Timestamp01,
                                zero_id_nxt01,
                                lead_state_nxt01,
                                file_dur,
                                file_exist[ch, :],
                                SAMPLING_RATE_INPUT,
                            )
                            discon_val = ECG_Timestamp01_nxt[0] - ECG_Timestamp01[-1]

            # As one data is already loaded, check if it can be used and do not load that data again
            use_loaded_data = (
                                      (discon_val > 0) or (discon_val < 0 and is_overflow)
                              ) and displacement_cond == 0

            # Load data for channel 1
            if use_loaded_data and ch == 0:
                # use the data that has been loaded instead of laoding data again
                ECG1, ECG_Timestamp1, ECG1_nxt, ECG_Timestamp1_nxt = (
                    ECG01,
                    ECG_Timestamp01,
                    ECG01_nxt,
                    ECG_Timestamp01_nxt,
                )
                zero_id_curr1, zero_id_nxt1 = zero_id_curr01, zero_id_nxt01
                lead_state_current1, lead_state_nxt1 = (
                    lead_state_current01,
                    lead_state_nxt01,
                )
            else:
                (
                    ECG1,
                    ECG_Timestamp1,
                    ECG1_nxt,
                    ECG_Timestamp1_nxt,
                    zero_id_curr1,
                    zero_id_nxt1,
                    lead_state_current1,
                    lead_state_nxt1,
                ) = get_ECG_TS_file(
                    ch1_dir,
                    list_ECG1_files,
                    iList,
                    ECG1_nxt,
                    ECG_Timestamp1_nxt,
                    zero_id_nxt1,
                    lead_state_nxt1,
                    file_dur,
                    file_exist[0, :],
                    SAMPLING_RATE_INPUT,
                )

            # compute missing duration in the files
            if iList == 0 and (not cond_first_extra_file):
                missing_ch1 = (
                        missing_ch1 + np.size(zero_id_curr1) + np.size(zero_id_nxt1)
                )
            elif (
                    iList > 0
                    and iList < No_files - 1
                    and not (
                    cond_next_last_extra_files or cond_next_before_last_extra_files
            )
            ):
                missing_ch1 = missing_ch1 + np.size(zero_id_nxt1)

            ## Load data for channel 2
            if use_loaded_data and ch == 1:
                # use the data that has been loaded instead of laoding data again
                ECG2, ECG_Timestamp2, ECG2_nxt, ECG_Timestamp2_nxt = (
                    ECG01,
                    ECG_Timestamp01,
                    ECG01_nxt,
                    ECG_Timestamp01_nxt,
                )
                zero_id_curr2, zero_id_nxt2 = zero_id_curr01, zero_id_nxt01
                lead_state_current2, lead_state_nxt2 = (
                    lead_state_current01,
                    lead_state_nxt01,
                )
            else:
                (
                    ECG2,
                    ECG_Timestamp2,
                    ECG2_nxt,
                    ECG_Timestamp2_nxt,
                    zero_id_curr2,
                    zero_id_nxt2,
                    lead_state_current2,
                    lead_state_nxt2,
                ) = get_ECG_TS_file(
                    ch2_dir,
                    list_ECG2_files,
                    iList,
                    ECG2_nxt,
                    ECG_Timestamp2_nxt,
                    zero_id_nxt2,
                    lead_state_nxt2,
                    file_dur,
                    file_exist[1, :],
                    SAMPLING_RATE_INPUT,
                )

            # compute missing duration in the files
            if iList == 0 and (not cond_first_extra_file):
                missing_ch2 = (
                        missing_ch2 + np.size(zero_id_curr2) + np.size(zero_id_nxt2)
                )
            elif (
                    iList > 0
                    and iList < No_files - 1
                    and not (
                    cond_next_last_extra_files or cond_next_before_last_extra_files
            )
            ):
                missing_ch2 = missing_ch2 + np.size(zero_id_nxt2)

            # Load data for channel 3
            if use_loaded_data and ch == 2:
                # use the data that has been loaded instead of laoding data again
                ECG3, ECG_Timestamp3, ECG3_nxt, ECG_Timestamp3_nxt = (
                    ECG01,
                    ECG_Timestamp01,
                    ECG01_nxt,
                    ECG_Timestamp01_nxt,
                )
                zero_id_curr3, zero_id_nxt3 = zero_id_curr01, zero_id_nxt01
                lead_state_current3, lead_state_nxt3 = (
                    lead_state_current01,
                    lead_state_nxt01,
                )
            else:
                (
                    ECG3,
                    ECG_Timestamp3,
                    ECG3_nxt,
                    ECG_Timestamp3_nxt,
                    zero_id_curr3,
                    zero_id_nxt3,
                    lead_state_current3,
                    lead_state_nxt3,
                ) = get_ECG_TS_file(
                    ch3_dir,
                    list_ECG3_files,
                    iList,
                    ECG3_nxt,
                    ECG_Timestamp3_nxt,
                    zero_id_nxt3,
                    lead_state_nxt3,
                    file_dur,
                    file_exist[2, :],
                    SAMPLING_RATE_INPUT,
                )
            # compute missing duration in the files
            if iList == 0 and (not cond_first_extra_file):
                missing_ch3 = (
                        missing_ch3 + np.size(zero_id_curr3) + np.size(zero_id_nxt3)
                )
            elif (
                    iList > 0
                    and iList < No_files - 1
                    and not (
                    cond_next_last_extra_files or cond_next_before_last_extra_files
            )
            ):
                missing_ch3 = missing_ch3 + np.size(zero_id_nxt3)

            ecg_siz = int(file_dur[0, iList] * SAMPLING_RATE_INPUT / 1000)
            sb1 = int(np.sum(file_exist[0, 0:iList] == 0))
            sb2 = int(np.sum(file_exist[1, 0:iList] == 0))
            sb3 = int(np.sum(file_exist[2, 0:iList] == 0))

            if np.sum(file_exist[:, iList]) < 3:
                exist_id = np.where(file_exist[:, iList] == 1)[0][0]
                if exist_id == 0:
                    ECG_Timestamp2 = ECG_Timestamp1
                    ECG_Timestamp3 = ECG_Timestamp1
                elif exist_id == 1:
                    ECG_Timestamp1 = ECG_Timestamp2
                    ECG_Timestamp3 = ECG_Timestamp2
                elif exist_id == 2:
                    ECG_Timestamp1 = ECG_Timestamp3
                    ECG_Timestamp2 = ECG_Timestamp3
                if file_exist[0, iList] == 0:
                    ECG1 = (np.ones([ecg_siz, 1]) * np.nan)[:, 0]
                if file_exist[1, iList] == 0:
                    ECG2 = (np.ones([ecg_siz, 1]) * np.nan)[:, 0]
                if file_exist[2, iList] == 0:
                    ECG3 = (np.ones([ecg_siz, 1]) * np.nan)[:, 0]

            ######################################## Check if there is any misalignment between 3-channels
            # misalignment means when the timestamps of the ECG files are not same.
            # in that case, we ignore those files and fill them with zero.
            if (
                    np.size(ECG_Timestamp1)
                    == np.size(ECG_Timestamp2)
                    == np.size(ECG_Timestamp3)
            ):
                id12 = np.abs(
                    np.sum(np.array(ECG_Timestamp1) - np.array(ECG_Timestamp2))
                )
                id13 = np.abs(
                    np.sum(np.array(ECG_Timestamp1) - np.array(ECG_Timestamp3))
                )
            else:
                id12 = id13 = 1

            if np.size(ECG_Timestamp1_nxt) == np.size(ECG_Timestamp2_nxt) == np.size(
                    ECG_Timestamp3_nxt
            ) > 0 and (
                    np.sum(ECG_Timestamp1_nxt - ECG_Timestamp2_nxt)
                    == np.sum(ECG_Timestamp1_nxt - ECG_Timestamp3_nxt)
                    == 0
            ):
                id12_nxt = np.abs(
                    np.sum(np.array(ECG_Timestamp1_nxt) - np.array(ECG_Timestamp2_nxt))
                )
                id13_nxt = np.abs(
                    np.sum(np.array(ECG_Timestamp1_nxt) - np.array(ECG_Timestamp3_nxt))
                )
            else:
                id12_nxt = 1
                id13_nxt = 1

            # misalignment condition
            condition_nxt = id12_nxt > 0 or id13_nxt > 0
            next_zero1 = ((iList + 1) in N_rem1[ff]) or condition_nxt
            next_zero2 = ((iList + 1) in N_rem2[ff]) or condition_nxt
            next_zero3 = ((iList + 1) in N_rem3[ff]) or condition_nxt
            #######
            condition1 = id12 > 0 or id13 > 0  # misalignment
            condition2 = (
                    (iList in N_rem1[ff]) or (iList in N_rem2[ff]) or (iList in N_rem3[ff])
            )

            if condition1 or condition2:
                # if condition1:
                #     Line_txt = [
                #         " Error: Misalignment:",
                #         "File Name ch1: " + list_ECG1_files[iList],
                #         "File Name ch2: " + list_ECG2_files[iList],
                #         "File Name ch3: " + list_ECG3_files[iList],
                #     ]
                #     write_log_line(Line_txt, save_path, "Log_file.txt")
                #     # Crash

                # if this case happens, fill in the files with zero and continue to keep tha number of files fix.
                # 14 Oct 2022
                L_sig = np.size(ECG1)
                ECG1 = (np.ones([L_sig, 1]) * np.nan)[:, 0]
                ECG2 = (np.ones([L_sig, 1]) * np.nan)[:, 0]
                ECG3 = (np.ones([L_sig, 1]) * np.nan)[:, 0]

                # Add these ECG files into the missing data
                missing_ch1 = missing_ch1 + L_sig
                missing_ch2 = missing_ch2 + L_sig
                missing_ch3 = missing_ch3 + L_sig

            ####################################### Compute the gap between two files based on pod counters
            # as the pod counter is wrapped every 4.6 hour, I just check the pod counters if the differences between
            # two unix is less than half an hour

            if iList > 0 and not (
                    int(list_ECG1_files[iList].split("-")[2])
                    == int(list_ECG1_files[iList - 1].split("-")[2])
            ):  # there is a pod change
                gap_duration = (
                        list_all_data[iList]
                        - list_all_data[iList - 1]
                        - file_dur[0][iList - 1]
                )
            else:
                iList_id = [iList - 1, iList]
                current_first_pod_counter = ECG_Timestamp1[0]
                gap_duration = gap_computation_pod(
                    iList_id,
                    previous_last_pod_counter,
                    current_first_pod_counter,
                    list_all_data,
                    file_dur,
                    save_path,
                )
            #############################################################################
            #  Compute the gap between the current and previous file and if there is any issue, remove the problematic file
            if gap_duration < 0:
                # negative gap indicates that there is a timing problem between two successive ECG files.
                # The strategy here is to remove the file in order to prevent further issue
                # We also keep the track of the files in the log file
                # Line_txt = [
                #     "Error: There is a timing issue between the following files:",
                #     "File Name: " + (list_ECG_ch[iList - 1]),
                #     "File Name: " + (list_ECG_ch[iList]),
                # ]
                # write_log_line(Line_txt, save_path, "Log_file.txt")

                ######
                # If there is an issue between ECG files, it should be removed from the list of the ECG files.
                No_files = No_files - 1
                #############
                if ff == id_ff_last_files[0][0]:
                    id_ff_last_files[0][1] = id_ff_last_files[0][1] - 1
                if ff == id_ff_last_files[1][0]:
                    id_ff_last_files[1][1] = id_ff_last_files[1][1] - 1

                list_ECG1_files = np.delete(list_ECG1_files, iList)
                list_ECG2_files = np.delete(list_ECG2_files, iList)
                list_ECG3_files = np.delete(list_ECG3_files, iList)

                list_all_data = np.delete(list_all_data, iList)
                list_ECG_ch = np.delete(list_ECG_ch, iList)
                list_ts_ch = np.delete(list_ts_ch, iList)

                sb1 = int(np.sum(file_exist[0, 0: (iList - 1)] == 0))
                sb2 = int(np.sum(file_exist[1, 0: (iList - 1)] == 0))
                sb3 = int(np.sum(file_exist[2, 0: (iList - 1)] == 0))

                l1 = np.delete(l1, iList - sb1)
                l2 = np.delete(l2, iList - sb2)
                l3 = np.delete(l3, iList - sb3)

                file_dur = np.delete(file_dur, iList, axis=1)
                file_exist = np.delete(file_exist, iList, axis=1)

            else:
                # check for lead off. If there are data in all channels (condition1) with at least one lead off (condition2)
                condition1 = (
                        len(lead_state_current1) > 1
                        and len(lead_state_current2) > 1
                        and len(lead_state_current3) > 1
                )
                condition2 = (
                        np.mean(lead_state_current1) != 1
                        or np.mean(lead_state_current2) != 1
                        or np.mean(lead_state_current3) != 1
                )
                if condition1 and condition2 and not (extra_file_condition):
                    # compute lead off flag
                    ecg_glob, ecg_glob_ts = estimate_ecg_glob_lead_flag(
                        lead_state_current1,
                        lead_state_current2,
                        lead_state_current3,
                        [
                            list(ECG_Timestamp1),
                            list(ECG_Timestamp2),
                            list(ECG_Timestamp3),
                        ],
                    )
                    # Compute the average of the last 5-sec in the lead off flag. The average value of less than 1 indicates
                    # the possibility of a lead ff. Note this method of computing lead off is not completely exact, but it
                    # is a simulation of what happen in firmware
                    lead_status.append([ecg_glob[-1], list_all_data[iList]])
                else:
                    lead_status.append([1, list_all_data[iList]])

                ####################################### prepare data and store it
                # store the data with the names of the file for channel

                L_sig = np.size(ECG1)

                # set padding duration which is different for 0.5 and 0.05 HZ filters. The padding duration is an estimation
                # of the required time to get stable result from the filter when the transient effect passes
                if HP_OPTION == 0:
                    N_padd = SAMPLING_RATE_INPUT * 5
                elif HP_OPTION == 1:
                    N_padd = SAMPLING_RATE_INPUT * 20

                ################################## detect if there is any gap to the previous and next file:
                Thr = N_padd / SAMPLING_RATE_INPUT
                # as the previous file has been processed, the missing to the previous should be same for all three channels
                file_exist_all = file_exist[0, :]
                file_exist_all[max(0, iList - 1)] = 1
                file_exist_all[iList] = 1
                missing_to_prev = gap_computation_unix(
                    [max(0, iList - 1), iList],
                    Thr,
                    file_exist_all,
                    file_dur[0, :],
                    list_all_data,
                )

                ## to be used for lead off computation duration
                all_gap_prev.append(missing_to_prev)

                missing_to_next_ch1 = missing_to_next_ch2 = missing_to_next_ch3 = (
                        2 * Thr
                )
                pod_not_cahnged = iList > 0 and not (
                        int(list_ECG1_files[iList].split("-")[2])
                        == int(list_ECG1_files[iList - 1].split("-")[2])
                )  # there is a pod change
                if np.size(ECG_Timestamp1_nxt) > 0 and pod_not_cahnged:
                    missing_to_next_ch1 = (
                            gap_computation_pod(
                                [iList, iList + 1],
                                ECG_Timestamp1[-1],
                                ECG_Timestamp1_nxt[0],
                                list_all_data,
                                file_dur,
                            )
                            / 1000
                    )
                if np.size(ECG_Timestamp2_nxt) > 0 and pod_not_cahnged:
                    missing_to_next_ch2 = (
                            gap_computation_pod(
                                [iList, iList + 1],
                                ECG_Timestamp2[-1],
                                ECG_Timestamp2_nxt[0],
                                list_all_data,
                                file_dur,
                            )
                            / 1000
                    )
                if np.size(ECG_Timestamp3_nxt) > 0 and pod_not_cahnged:
                    missing_to_next_ch3 = (
                            gap_computation_pod(
                                [iList, iList + 1],
                                ECG_Timestamp3[-1],
                                ECG_Timestamp3_nxt[0],
                                list_all_data,
                                file_dur,
                            )
                            / 1000
                    )

                if (
                        iList > 0 and iList < No_files
                ):  # and not(cond_next_last_extra_files or cond_next_before_last_extra_files):
                    gap1 = gap_duration
                    if gap_duration == MISSING_SAMPLES_THRESHOLD:
                        gap1 = int(list_all_data[iList] - list_all_data[iList - 1])
                    missing_files = missing_files + gap1 / 1000  # np.round(max_val, 3)

                ########### Generate the previous and next segment to add to the current segment before applying the filters

                # if there is not any previous file, fill previous part using the data in the current file
                # otherwise, add the estimated gap value between the previous data and the current one
                if missing_to_prev > Thr:
                    previous_data_ch1 = ECG1[0:N_padd]
                    previous_data_ch2 = ECG2[0:N_padd]
                    previous_data_ch3 = ECG3[0:N_padd]
                else:
                    if missing_to_prev > 0:
                        gap_samples = int(missing_to_prev * SAMPLING_RATE_INPUT)
                        # previous_data_ch1 = np.hstack(((np.ones([gap_samples, 1]) * np.nan)[:,0] , previous_data_ch1))
                        # previous_data_ch2 = np.hstack(((np.ones([gap_samples, 1]) * np.nan)[:, 0], previous_data_ch2))
                        # previous_data_ch3 = np.hstack(((np.ones([gap_samples, 1]) * np.nan)[:, 0], previous_data_ch3))
                        previous_data_ch1 = np.hstack(
                            (
                                previous_data_ch1,
                                (np.ones([gap_samples, 1]) * np.nan)[:, 0],
                            )
                        )
                        previous_data_ch2 = np.hstack(
                            (
                                previous_data_ch2,
                                (np.ones([gap_samples, 1]) * np.nan)[:, 0],
                            )
                        )
                        previous_data_ch3 = np.hstack(
                            (
                                previous_data_ch3,
                                (np.ones([gap_samples, 1]) * np.nan)[:, 0],
                            )
                        )

                ### If the previous segment duration is less than the N_padd,add extra data to reach to the N_padd in order
                # to remove the transient effect of the filter
                if np.size(previous_data_ch1) < N_padd:
                    previous_data_ch1 = expand_seg_dur(previous_data_ch1, N_padd)
                    previous_data_ch2 = expand_seg_dur(previous_data_ch2, N_padd)
                    previous_data_ch3 = expand_seg_dur(previous_data_ch3, N_padd)

                ############################################################################################################
                # If there is not any next file, fill next part using the data in the current file
                # otherwise, add the estimated gap value between the current one and the next one

                if (
                        ((iList - sb1) == np.size(l1) - 1)
                        or (missing_to_next_ch1 > Thr)
                        or (missing_to_next_ch1 < 0)
                ):  # or next_zero1:
                    next_5sec_ch1 = ECG1[max(0, L_sig - N_padd): L_sig]
                else:
                    next_5sec_ch1 = ECG1_nxt[0:N_padd]
                    if missing_to_next_ch1 > 0:
                        gap_samples = int(missing_to_next_ch1 * SAMPLING_RATE_INPUT)
                        next_5sec_ch1 = np.hstack(
                            (next_5sec_ch1, (np.ones([gap_samples, 1]) * np.nan)[:, 0])
                        )

                if (
                        ((iList - sb2) == np.size(l2) - 1)
                        or (missing_to_next_ch2 > Thr)
                        or (missing_to_next_ch2 < 0)
                ):  # or next_zero2:
                    next_5sec_ch2 = ECG2[max(0, L_sig - N_padd): L_sig]
                else:
                    next_5sec_ch2 = ECG2_nxt[0:N_padd]
                    if missing_to_next_ch2 > 0:
                        gap_samples = int(missing_to_next_ch2 * SAMPLING_RATE_INPUT)
                        next_5sec_ch2 = np.hstack(
                            (next_5sec_ch2, (np.ones([gap_samples, 1]) * np.nan)[:, 0])
                        )

                if (
                        ((iList - sb3) == np.size(l3) - 1)
                        or (missing_to_next_ch3 > Thr)
                        or (missing_to_next_ch3 < 0)
                ):  # or next_zero3:
                    next_5sec_ch3 = ECG3[max(0, L_sig - N_padd): L_sig]
                else:
                    next_5sec_ch3 = ECG3_nxt[0:N_padd]
                    if missing_to_next_ch3 > 0:
                        gap_samples = int(missing_to_next_ch3 * SAMPLING_RATE_INPUT)
                        next_5sec_ch3 = np.hstack(
                            (next_5sec_ch3, (np.ones([gap_samples, 1]) * np.nan)[:, 0])
                        )

                ### If the previous segment duration is less than the N_padd,add extra data to reach to the N_padd in order
                # to remove the transient effect of the filter
                if np.size(next_5sec_ch1) < N_padd:
                    next_5sec_ch1 = expand_seg_dur(next_5sec_ch1, N_padd)
                if np.size(next_5sec_ch2) < N_padd:
                    next_5sec_ch2 = expand_seg_dur(next_5sec_ch2, N_padd)
                if np.size(next_5sec_ch3) < N_padd:
                    next_5sec_ch3 = expand_seg_dur(next_5sec_ch3, N_padd)

                ############################################################################################################

                ECG1_padding = np.insert(ECG1, 0, previous_data_ch1)
                ECG1_padding = np.insert(
                    ECG1_padding, np.size(ECG1_padding), next_5sec_ch1
                )

                ECG2_padding = np.insert(ECG2, 0, previous_data_ch2)
                ECG2_padding = np.insert(
                    ECG2_padding, np.size(ECG2_padding), next_5sec_ch2
                )

                ECG3_padding = np.insert(ECG3, 0, previous_data_ch3)
                ECG3_padding = np.insert(
                    ECG3_padding, np.size(ECG3_padding), next_5sec_ch3
                )

                N_padd_start = np.size(previous_data_ch1)
                N_padd_end = np.size(next_5sec_ch1)

                # prepare data and store it if it is not an extra file.
                if not extra_file_condition:
                    output_sig = prep_n_save(
                        ECG1_padding,
                        ECG2_padding,
                        ECG3_padding,
                        filename,
                        save_path,
                        N_padd_start,
                        N_padd_end,
                        HP_OPTION,
                        True,
                    )

                if count == 0:
                    last_prev_ts = list_all_data[0]
                if count > 0:
                    if gap_duration >= MISSING_SAMPLES_THRESHOLD:
                        gap_duration_accurate = (list_all_data[iList] - file_dur[0][iList]) - last_prev_ts
                    else:
                        gap_duration_accurate = gap_duration

                    diff_to_previous_samples = int(
                        gap_duration_accurate * SAMPLING_RATE_OUTPUT / 1000
                    )

                    if diff_to_previous_samples > 0:
                        empty_segment = generate_empty_samples(
                            diff_to_previous_samples
                        )

                        all_signals = np.vstack((all_signals, empty_segment), dtype=NP_FORMAT)
                        del empty_segment
                    last_prev_ts = (
                            last_prev_ts + file_dur[0][iList] + gap_duration_accurate
                    )

                all_signals = np.vstack((all_signals, output_sig), dtype=NP_FORMAT)
                count += 1
                del output_sig
                gc.collect()

                # store the last 5-sec of the current ECG file as the previous ECG for the next file
                previous_data_ch1 = ECG1[(L_sig - N_padd): L_sig]
                previous_data_ch2 = ECG2[(L_sig - N_padd): L_sig]
                previous_data_ch3 = ECG3[(L_sig - N_padd): L_sig]

                previous_last_pod_counter = ECG_Timestamp1[-1]

                iList += 1

        LOGGER.info("All files are processed successfully!")

        if not (start_time is None):
            first_ts = list_all_data[0] - file_dur[0, 0]
            append_start_gap = max(0, first_ts - start_time)
            append_start_samples = int(SAMPLING_RATE_OUTPUT * append_start_gap / 1000)
            if append_start_samples > 0:
                empty_segment = generate_empty_samples(append_start_samples)
                all_signals = np.vstack((empty_segment, all_signals), dtype=NP_FORMAT)
                del empty_segment

        if not (end_time is None):
            append_end_gap = max(0, end_time - last_prev_ts)
            append_end_samples = int(SAMPLING_RATE_OUTPUT * append_end_gap / 1000)
            if append_end_samples > 0:
                empty_segment = generate_empty_samples(append_end_samples)
                all_signals = np.vstack((all_signals, empty_segment), dtype=NP_FORMAT)
                del empty_segment

        if not os.path.exists(save_path):
            os.makedirs(save_path)

        LOGGER.info("Calling save2edf")
        filename = f"{filename}.edf"
        save2edf(
            all_signals,
            filename,
            fs=SAMPLING_RATE_OUTPUT,
            units="mV",
            write_dir=save_path,
        )

        LOGGER.info(f"file is written successfully: {filename}")
        del all_signals

        return os.path.join(save_path, filename)


if __name__ == "__main__":
    ############################################### input and output directory
    # Test_data:  G:\Shared drives\Sleep_apnea_project\psg_apnea_study_data\Skiin_data\MYNT0008\ECG
    ecgdata_directory = r"..."  # ecg data directory including ch_1, ch_2 and ch_3
    start_time = 111111
    end_time = 222222
    zip_file_path = main_holter_process(ecgdata_directory, start_time, end_time)
