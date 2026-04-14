import os
from concurrent.futures import ThreadPoolExecutor
import tempfile
from time import time

import boto3
from boto3.dynamodb.conditions import Key

from aws_supporting_functions import get_group_info
from aws_audit_operations import bulk_update_holter_request_table
from holter_processor_util import eta
import cardiologs
from gen_1_0_holter_preparation import main_holter_process
from aws_s3_operations import upload_file_to_s3


from environment import (
    AWS_REGION,
    AWS_BASE_ECG_TABLE_NAME,
    AWS_HOLTER_BUCKET,
    LOGGER
)


def get_ecg_file_names_for_a_pod(pod_id, start_ts_ms, end_ts_ms):
    channels = [1, 2, 3]
    condition_expression = Key("podId").eq(pod_id) & Key("timestamp").between(
        start_ts_ms, end_ts_ms
    )

    total_files = 0

    ddb = boto3.resource(
        service_name="dynamodb", region_name=AWS_REGION
    )
    ecg_files = {1: [], 2: [], 3: []}

    for ch in channels:
        table_name = f"{AWS_BASE_ECG_TABLE_NAME}{ch}"
        ddb_table = ddb.Table(table_name)

        response = ddb_table.query(KeyConditionExpression=condition_expression)
        ecg_files[ch] = [item["value"] for item in response.get("Items", [])]
        while "LastEvaluatedKey" in response:
            response = ddb_table.query(
                KeyConditionExpression=condition_expression,
                ExclusiveStartKey=response["LastEvaluatedKey"],
            )
            ecg_files[ch].extend([item["value"] for item in response.get("Items", [])])

        total_files = total_files + len(ecg_files[ch])
    LOGGER.info(f"{total_files} files to be processed")
    return ecg_files


def get_ecg_file_names_for_all_pods(pods_history):
    ecg_files = {}
    ch_files_count = {}
    total_files_count = 0

    for pod_history in pods_history:
        try:
            pod_id = pod_history.get("pod_id")
            start_ts_ms = pod_history.get("start_ts_ms")
            end_ts_ms = pod_history.get("end_ts_ms")

            LOGGER.info(
                f"Fetching ecg file names for {pod_id=}, {start_ts_ms=}, {end_ts_ms=}"
            )

            pod_ecg_files = get_ecg_file_names_for_a_pod(pod_id, start_ts_ms, end_ts_ms)

            for key, value in pod_ecg_files.items():
                total_files_count += len(value)
                ch_files_count[key] = ch_files_count.get(key, 0) + len(value)
                if key in ecg_files:
                    ecg_files[key].extend(value)
                else:
                    ecg_files[key] = value
        except Exception as e:
            LOGGER.info(f"Error downloading {str(e)}")

    LOGGER.info(
        f"Total files to be downloaded: {total_files_count}. Files per channel: {ch_files_count}"
    )
    return ecg_files


def download_ecg_files(temp_dir, ecg_files):
    s3 = boto3.client(service_name="s3", region_name=AWS_REGION)
    total_downloaded = 0

    with ThreadPoolExecutor() as executor:
        futures = []
        for ch, s3_paths in ecg_files.items():
            ch_dir = os.path.join(temp_dir, f"ch_{str(ch)}")
            os.makedirs(ch_dir, exist_ok=True)

            futures.append(executor.submit(download_files, s3, s3_paths, ch_dir))

        for future in futures:
            total_downloaded += future.result()

    LOGGER.info(f"Total files downloaded {total_downloaded}")


def download_files(s3, s3_paths, target_dir):
    downloaded_count = 0
    for s3_path in s3_paths:
        try:
            bucket_name, file_key = s3_path.split("/", 1)
            response = s3.list_objects_v2(Bucket=bucket_name, Prefix=file_key)

            for obj in response.get("Contents", []):
                file_name = os.path.basename(obj["Key"])
                file_path = os.path.join(target_dir, file_name)
                s3.download_file(bucket_name, obj["Key"], file_path)
                downloaded_count += 1
        except Exception as e:
            LOGGER.info(f"Error downloading {s3_path}: {str(e)}")
    return downloaded_count


def process(message_body):
    request_id = message_body["id"]
    user_id = message_body["user_id"]
    study_start_ts_ms = message_body.get("study_start_ts_ms")
    study_end_ts_ms = message_body.get("study_end_ts_ms")
    pods_history = message_body.get("history", [])

    all_ecg_file_names = get_ecg_file_names_for_all_pods(pods_history)

    n_ecg_files = len(all_ecg_file_names)
    bulk_update_holter_request_table(
        request_id=request_id,
        data={
            "eta": eta(n_ecg_files),
        },
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        LOGGER.info(f"temp directory: {temp_dir=}")
        download_ecg_files(temp_dir, all_ecg_file_names)
        LOGGER.info("files have been downloaded")

        output_path = os.path.join(temp_dir, "output")
        os.makedirs(output_path, exist_ok=True)
        LOGGER.info(f"{output_path} created")

        ecg_file = main_holter_process(temp_dir, user_id, start_time=study_start_ts_ms)
        LOGGER.info(f"Ecg file has been generated at {ecg_file=}")

        s3_object_name = f"{user_id}/{request_id}.edf"

        upload_file_to_s3(
            file_name=ecg_file,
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

        if os.path.exists(ecg_file):
            LOGGER.info("Preparing and uploading data for cardiologs")
            message_body["group"] = get_group_info(message_body.get("group_id"))
            cardiologs.upload(message_body, ecg_file)
