import boto3
import json
from time import time
import traceback

from aws_audit_operations import update_holter_request_table
from environment import (
    AWS_REGION,
    HOLTER_CARDIOLOGS_SQS,
    SQS_VISIBILITY_TIMEOUT_SECONDS,
    LOGGER
)
from processor import process_message


def poll_sqs(holter_cardiologs_sqs, region, visibility_timeout):
    LOGGER.info(
        f"Starting poll_sqs. {holter_cardiologs_sqs=}, {region=}, {visibility_timeout=}"
    )
    sqs = boto3.client("sqs", region_name=region)
    while True:
        response = sqs.receive_message(
            QueueUrl=holter_cardiologs_sqs,
            MaxNumberOfMessages=1,
            WaitTimeSeconds=20,
            VisibilityTimeout=visibility_timeout,
        )

        messages = response.get("Messages", [])

        for message in messages:
            LOGGER.info(f"Message Received: {message}")
            body = json.loads(message["Body"])

            request_id = body['id']

            # Update the Audit Log
            if not update_holter_request_table(
                request_id=request_id,
                field='read_from_queue_timestamp',
                value=int(time()*1000)
            ):
                LOGGER.info(f"Failed to update the Holter Request Table for request_id: {request_id}")
                continue

            # Remove the Message from the Queue immediately.
            # This removes the issue of studies that take longer than the visibility timeout
            try:
                sqs.delete_message(
                    QueueUrl=holter_cardiologs_sqs, ReceiptHandle=message["ReceiptHandle"]
                )
            except Exception as e:
                LOGGER.info(f"Error occurred when deleting message {message['ReceiptHandle']}")
                LOGGER.info(f"{str(e)}")
                LOGGER.info(traceback.print_exc())

            LOGGER.info(f"Processing Body: {body}")
            try:
                process_message(body)
            except Exception as e:
                LOGGER.info(f"Error occurred when processing {body}")
                LOGGER.info(f"{str(e)}")
                # LOGGER.info(traceback.print_exc())

                # Update the Audit Log
                update_holter_request_table(
                    request_id=request_id,
                    field='request_status_message',
                    value=str(e)
                )

def get_lambda_version_from_file(filename="version.txt"):
    """
    Reads the Lambda version from a file.
    :param filename: The file containing the version string.
    :return: The version string, or '0.0.0' if not found.
    """
    try:
        with open(filename, "r") as f:
            version = f.read().strip()
            return version
    except Exception as e:
        LOGGER.warning(f"Could not read version from {filename}: {e}")
        return "0.0.0"

if __name__ == "__main__":
    LOGGER.info(f"Starting lambda_handler version {get_lambda_version_from_file()}")
    LOGGER.info(f"Processor is Ready. Starting polling...")
    poll_sqs(
        HOLTER_CARDIOLOGS_SQS,
        AWS_REGION,
        visibility_timeout=int(SQS_VISIBILITY_TIMEOUT_SECONDS),
    )
