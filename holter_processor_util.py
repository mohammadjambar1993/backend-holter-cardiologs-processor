import time


def eta(n_files) -> int:
    """
    Calculate the estimated time of arrival for the current process
    :param n_files: Number of files to process
    :return: Estimated time of arrival
    eta = current time + ((number of files to download * 1 min / 1000) * 1.1) - assuming that 1000 files are
    being downloaded and processed within 1 min give or take and adding 10% of additional computational
    costs on processing and uploading zip file
    """
    now = int(time.time())
    if n_files <= 0:
        return now
    return int(now + n_files * 60 * 1.1)


if __name__ == "__main__":
    print(eta(1000))
