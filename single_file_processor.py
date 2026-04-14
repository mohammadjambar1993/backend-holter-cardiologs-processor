# -*- coding: utf-8 -*-
"""
This is the main body of 3rd Party Holter Preparation code
"""
import numpy as np

from export_data_preparation import prep_ecg

# input data sampling frequency
FS = 320
PACKET_TIMES_MS = 75
ACCEPTABLE_TIME_ERROR_MS = 5000

# The option for HP filter:
# option = 0 --- 0.5  Hz High-pass filter
# option = 1 --- 0.03 Hz High-pass filter (default)
OPTION = 1
###
if OPTION == 0:
    N_PAD = int(FS * 5)
elif OPTION == 1:
    N_PAD = int(FS * 30)


def expand_seg_dur(previous_data_ch1, method):
    assert method in ["nxt", "prv"]

    nr = int(np.floor(N_PAD / (previous_data_ch1.shape[1])) + 1)
    seg = np.tile(previous_data_ch1, (1, nr))
    if method == "nxt":
        return seg[:, :N_PAD]
    elif method == "prv":
        return seg[:, -N_PAD:]


def prepare_prev_seg(prev_file, ecg_curr, gap_prev):
    """
    Prepare the segment to be appended to the data before filtering
    if there is not any previous file, fill previous part using the data in the current file
    otherwise, add the estimated gap value between the previous data and the current one
    """

    if not prev_file or len(prev_file.get("body", [])) == 0 or (gap_prev > N_PAD):
        previous_ecg = ecg_curr[:, 0:N_PAD][:, ::-1]
    else:
        ecg_prev = get_ecg(prev_file["body"])
        l_prev = ecg_prev.shape[1]
        gap_samples = int(gap_prev * FS / 1000)
        if gap_samples > 0:
            previous_ecg = np.hstack(
                (ecg_prev[:, l_prev - N_PAD:], (np.ones([3, gap_samples]) * np.nan))
            )
        else:
            previous_ecg = ecg_prev[:, max(0, l_prev - N_PAD):]
    ### If the previous segment duration< N_PAD, add extra data to reach to the N_padd in order
    # to remove the transient effect of the filter
    if 0 < previous_ecg.shape[1] < N_PAD:
        previous_ecg = expand_seg_dur(previous_ecg, "prv")

    return previous_ecg


def prepare_nxt_seg(ecg_curr, next_file, gap_nxt):
    """
    Prepare the segment to be appended to the data before filtering
    if there is not any next file, fill next part using the data in the current file
    otherwise, add the estimated gap value between the current data and the next one
    """

    if not next_file or len(next_file.get("body", [])) == 0 or (gap_nxt > N_PAD):
        l_curr = ecg_curr.shape[1]
        nxt_ecg = ecg_curr[:, (l_curr - N_PAD):][:, ::-1]
    else:
        ecg_nxt = get_ecg(next_file["body"])
        gap_samples = int(gap_nxt * FS / 1000)
        if gap_samples > 0:
            nxt_ecg = np.hstack(
                (
                    np.ones([3, gap_samples]) * np.nan,
                    ecg_nxt[:, : (N_PAD - gap_samples)],
                )
            )
        else:
            nxt_ecg = ecg_nxt[:, 0:N_PAD]
    ### If the previous segment duration< N_PAD, add extra data to reach to the N_PAD in order
    # to remove the transient effect of the filter
    if 0 < nxt_ecg.shape[1] < N_PAD:
        nxt_ecg = expand_seg_dur(nxt_ecg, "nxt")

    return nxt_ecg


def get_ecg(body):
    """
    merge ecg packets as a continuous signal for a whole ecg file
    """
    ecg1 = np.concatenate([packet["ecg1"] for packet in body])
    ecg2 = np.concatenate([packet["ecg2"] for packet in body])
    ecg3 = np.concatenate([packet["ecg3"] for packet in body])

    # Stack the concatenated arrays into the final ECG array
    return np.vstack([ecg1, ecg2, ecg3])


def check_file_validity(curr_file, nxt_file):
    """
    Check if the data is invalid
    if there is overlap between the timestamps of two files
    """
    is_valid = 1
    if len(curr_file) > 0 and len(nxt_file) > 0:

        ts_curr = curr_file["header"]["last_packet_timestamp"]
        ts_nxt = nxt_file["header"]["last_packet_timestamp"]

        curr_last_psc = curr_file["header"]["last_packet_sequence_counter"]
        curr_first_psc = curr_file["header"]["first_packet_sequence_counter"]
        file_dur_nxt = nxt_file["header"]["file_duration"]

        nxt_first_psc = nxt_file["header"]["first_packet_sequence_counter"]
        nxt_last_psc = nxt_file["header"]["last_packet_sequence_counter"]

        # # check if overlap
        is_overlap = 0
        gap_unix = abs(ts_nxt - ts_curr - PACKET_TIMES_MS * file_dur_nxt)
        gap_pod = (nxt_first_psc - curr_last_psc) * PACKET_TIMES_MS
        if (
                ts_curr <= ts_nxt
                and abs(gap_unix - gap_pod) < ACCEPTABLE_TIME_ERROR_MS
                and nxt_first_psc <= curr_last_psc
        ):
            is_overlap = max(curr_first_psc, nxt_first_psc) <= min(
                curr_last_psc, nxt_last_psc
            )

        # check if body is empty
        is_empty = len(curr_file["body"]) == 0

        # check if packet sequence counters are not in acending order
        is_not_ascending = False
        if not is_empty:
            psc_curr = np.array(
                [packet["packet_sequence"] for packet in curr_file["body"]]
            )
            if psc_curr.shape[0] > 1:
                diff_psc_curr = np.diff(psc_curr)
                is_not_ascending = not (
                        np.max(diff_psc_curr) == np.min(diff_psc_curr) == 1
                )

        if is_overlap | is_empty | is_not_ascending:
            is_valid = 0

    return int(is_valid)


def gap_computation(current_file, next_file):
    """
    Compute the accurate gap between two successive ECG files if the differences
    between the unix of the files is less than a threshold (in miliseconds)
    """
    threshold = 1800 * 1000
    if len(current_file) == 0 or len(next_file) == 0:
        gap_duration = threshold

    else:
        ts_curr = current_file["header"]["last_packet_timestamp"]
        ts_nxt = next_file["header"]["last_packet_timestamp"]
        file_dur_next = int(PACKET_TIMES_MS * next_file["header"]["file_duration"])
        gap_unix = ts_nxt - ts_curr - file_dur_next

        if (ts_nxt - ts_curr) < threshold:
            curr_last_psc = current_file["header"]["last_packet_sequence_counter"]
            nxt_first_psc = next_file["header"]["first_packet_sequence_counter"]
            diff_pod = nxt_first_psc - curr_last_psc - 1

            is_pod_reset = (
                    abs(gap_unix - diff_pod * PACKET_TIMES_MS) > ACCEPTABLE_TIME_ERROR_MS
            )

            is_overflow = (curr_last_psc > nxt_first_psc) and abs(
                (diff_pod + 2 ** 24) * 75 - gap_unix
            ) < ACCEPTABLE_TIME_ERROR_MS

            if not is_overflow and is_pod_reset:
                return max(0, gap_unix)

            if curr_last_psc < nxt_first_psc:  # gap
                gap_duration = max(0, diff_pod) * PACKET_TIMES_MS
            elif is_overflow:  # overflow
                gap_duration = max(0, (diff_pod + 2 ** 24) * 75)
            else:
                gap_duration = min(gap_unix, threshold)
        else:
            gap_duration = min(gap_unix, threshold)  # half an hour
    return gap_duration


def generate_processed_file(frequency, parsed_prev_file, parsed_current_file, parsed_next_file):
    """
    process the current ECG file using the previous and next files
    return empty if the file is not valid and should be removed
    """
    current_file = parsed_current_file.get("parsed_data", {})
    next_file = (
        parsed_next_file.get("parsed_data", {}) if parsed_next_file is not None else {}
    )
    prev_file = parsed_prev_file.get("parsed_data", {})

    # check the validity of the next file
    file_validity = check_file_validity(current_file, next_file)

    if not file_validity:
        return [], []

    # Compute the gap between prev and curr files
    gap_prev = gap_computation(prev_file, current_file)

    # Compute the gap between curr and next files
    gap_nxt = gap_computation(current_file, next_file)

    # expand previous and next files
    ecg_curr = get_ecg(current_file["body"])

    prev_seg = prepare_prev_seg(prev_file, ecg_curr, gap_prev)

    next_seg = prepare_nxt_seg(ecg_curr, next_file, gap_nxt)

    appended_ecg = np.hstack([prev_seg, ecg_curr, next_seg])

    ## prepare and save the current data
    processed_data = prep_ecg(appended_ecg, N_PAD, frequency)

    return processed_data, gap_prev
