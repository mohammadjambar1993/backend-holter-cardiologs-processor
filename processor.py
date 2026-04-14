import logging
import time
from typing import Tuple

import boto3
from boto3.dynamodb.conditions import Key

import gen_1_0_processor
import gen_1_1_processor

from environment import (
    AWS_REGION,
    AWS_BASE_ECG_TABLE_NAME,
    GEN10_FIRMWARE_GENERATION,
    GEN11_FIRMWARE_GENERATION,
    DEFAULT_FREQUENCY,
    FREQUENCY_KEY,
    LOGGER
)


def get_first_ecg_file_metadata(pod_history) -> Tuple[float, int]:
    firmware_gen_to_return = 1.0
    frequency_to_return = 60

    for pod in pod_history:
        pod_id = pod["pod_id"]
        start_ts_ms = pod["start_ts_ms"]
        end_ts_ms = pod["end_ts_ms"]

        condition_expression = Key("podId").eq(pod_id) & Key("timestamp").between(
            start_ts_ms, end_ts_ms
        )

        ddb = boto3.resource(
            service_name="dynamodb", region_name=AWS_REGION
        )
        table_name = f"{AWS_BASE_ECG_TABLE_NAME}1"
        ddb_table = ddb.Table(table_name)

        response = ddb_table.query(KeyConditionExpression=condition_expression, Limit=1)
        if not response["Items"]:
            LOGGER.info(f"No data found for pod {pod_id}")
            continue

        first_item = response["Items"][0]
        firmware_version = first_item["firmwareVersion"]
        # Frequency is not always present in the data, so we set a default value
        frequency_to_return = first_item.get("frequency", DEFAULT_FREQUENCY)

        LOGGER.info(f"Extracted firmware version {firmware_version} with frequency {frequency_to_return}")

        major_version = int(firmware_version.split(".")[0])

        firmware_gen_to_return = GEN11_FIRMWARE_GENERATION if major_version >= 18 else GEN10_FIRMWARE_GENERATION

    return firmware_gen_to_return, frequency_to_return


def process_message(message_body):
    status_code = 200
    response_body = {"status": "done"}

    current_time_ms = int(time.time() * 1000)
    history = message_body.get("history", [])
    if not history:
        LOGGER.info("No history found in the message body")
        raise ValueError("No history found in the message body")

    firmware_gen, frequency = get_first_ecg_file_metadata(history)

    if firmware_gen == 1.0:
        LOGGER.info("Processing Gen1.0 files")
        gen_1_0_processor.process(message_body)
    else:
        LOGGER.info("Processing Gen1.1 files")
        # Add frequency to the message body
        message_body[FREQUENCY_KEY] = frequency
        gen_1_1_processor.process(message_body)

    now = int(time.time() * 1000)
    LOGGER.info(f"it took {now - current_time_ms}ms to upload the files")
    return {"statusCode": status_code, "body": response_body}
