import os
import tempfile
import threading
from time import time
from pathlib import Path

from aws_s3_operations import upload_file_to_s3

from myant_data_parsers import DataParser, DataType

from aws_audit_operations import (
    update_holter_request_table,
    bulk_update_holter_request_table,
)
from aws_supporting_functions import get_group_info
from holter_processor_util import eta
import cardiologs

from environment import (
    AWS_HOLTER_BUCKET,
    FREQUENCY_KEY,
    PROCESSING_REGION_CANADA,
    LOGGER
)

from gen_1_1_holter_preparation import main_process


def process(message_body):
    request_id = message_body["id"]
    user_id = message_body["user_id"]
    frequency = message_body[FREQUENCY_KEY]
    mdp = DataParser(data_type=DataType.ECG, firmware_version="18.0.0.0")
    pods_history = message_body.get("history", [])
    mdp.prepare_pods_data(pods_history)
    LOGGER.info(f"Total Files to Process: {mdp.total_data_files()}")

    bulk_update_holter_request_table(
        request_id=request_id,
        data={
            "eta": eta(mdp.total_data_files()),
        },
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        LOGGER.info("Starting gen_1_1_processor.process")
        LOGGER.info(f"temp directory: {temp_dir=}")
        os.path.join(temp_dir, "output")

        ecg_dir = os.path.join(temp_dir, "ecg")
        total_files = mdp.total_data_files()
        stop_monitor = threading.Event()

        def _log_download_progress():
            last_milestone = 0
            while not stop_monitor.wait(timeout=20):
                try:
                    count = sum(len(f) for _, _, f in os.walk(ecg_dir))
                    milestone = (count // 1000) * 1000
                    if milestone > last_milestone:
                        LOGGER.info(f"Download progress: {count}/{total_files} files downloaded")
                        last_milestone = milestone
                except Exception:
                    pass

        monitor = threading.Thread(target=_log_download_progress, daemon=True)
        monitor.start()
        try:
            mdp.download_binary_files(target_dir=ecg_dir)
        finally:
            stop_monitor.set()
            monitor.join()

        # For gen 1.1 only channel 1 files exist and are processed.
        ecg_ch1_dir = os.path.join(ecg_dir, "ch_1")
        ecg_filepaths = [
            str(file_path)
            for file_path in sorted(Path(ecg_ch1_dir).glob("*"))
            if file_path.is_file()
        ]
        LOGGER.info(
            f"Files downloaded to: {ecg_dir}. Number of downloaded files: {len(ecg_filepaths)}"
        )
        filepaths_iter = iter(ecg_filepaths)

        study_start_ts_ms = message_body.get("study_start_ts_ms")

        zip_file = main_process(
            filepaths_iter=filepaths_iter,
            save_path=temp_dir,
            frequency=frequency,
            user_id=user_id,
            start_time=study_start_ts_ms
        )
        if zip_file and os.path.exists(zip_file):
            s3_object_name = f"{user_id}/{request_id}.edf"

            upload_file_to_s3(
                file_name=zip_file,
                bucket=AWS_HOLTER_BUCKET,
                object_name=s3_object_name,
            )
            LOGGER.info(f"File uploaded to s3")

            bulk_update_holter_request_table(
                request_id=request_id,
                data={
                    "files_processed_timestamp": int(time() * 1000),
                    "file_name": s3_object_name,
                },
            )

            LOGGER.info(f"continuous ecg file has been generated at {zip_file=}")

            LOGGER.info("Preparing and uploading data for third-party provider")
            group = get_group_info(message_body.get("group_id"))
            if not group:
                LOGGER.error(
                    f"Group not found for group_id: {message_body.get('group_id', 'Group Not Specified')}"
                )
                update_holter_request_table(
                    request_id=request_id,
                    field="request_status_message",
                    value="UserGroup Not Found. Exiting.",
                )
                update_holter_request_table(
                    request_id=request_id,
                    field="processing_status",
                    value="ERROR"
                )
                return
            message_body["group"] = group
            if group.get("sendToThirdParty", False):
                # This clinic is allowed to send data to third party
                region = group.get("region", "")
                if region.upper() == PROCESSING_REGION_CANADA:
                    cardiologs.upload(message_body, zip_file)
                else:
                    update_holter_request_table(
                        request_id=request_id,
                        field="request_status_message",
                        value="Data not sent to third party. Region either not present or not supported.",
                    )
                    update_holter_request_table(
                        request_id=request_id,
                        field="processing_status",
                        value="SUCCESS"
                    )
            else:
                update_holter_request_table(
                    request_id=request_id,
                    field="request_status_message",
                    value="Data not sent to third party. sendToThirdParty is not set for the Group object.",
                )
                update_holter_request_table(
                    request_id=request_id,
                    field="processing_status",
                    value="SUCCESS"
                )
        else:
            LOGGER.info(f"Zip File not created. Not Enough Files to Process.")
            update_holter_request_table(
                request_id=request_id,
                field="request_status_message",
                value="Zip File Not Created. Not Enough Files to Process.",
            )
            update_holter_request_table(
                request_id=request_id,
                field="processing_status",
                value="NO_DATA"
            )
