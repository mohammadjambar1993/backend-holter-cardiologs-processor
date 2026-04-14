import json
import os.path
from typing import List

import boto3
from boto3.dynamodb.conditions import Key, Attr
from botocore.exceptions import ClientError

from environment import (
    AWS_REGION,
    USERGROUP_TABLE_NAME,
    PROFILE_TABLE_NAME,
    USER_DOCTOR_ASSOCIATION_TABLE,
    USER_PATIENT_ID_ASSOCIATION_TABLE_NAME,
    SYMPTOMS_TABLE_NAME,
    LOGGER
)

DYNAMODB_CLIENT = boto3.resource(
    service_name="dynamodb", region_name=AWS_REGION
)


def get_group_info(group_id):
    if not group_id:
        return {}
    try:
        table = DYNAMODB_CLIENT.Table(USERGROUP_TABLE_NAME)
        response = table.get_item(Key={"id": group_id})
        return response.get("Item", {})
    except ClientError as e:
        LOGGER.error(f"Error fetching group info for group_id: {group_id}.\n  Error: {str(e)}")
        return {}


def get_profile_info(user_id):
    try:
        table = DYNAMODB_CLIENT.Table(PROFILE_TABLE_NAME)
        response = table.get_item(Key={"userId": user_id})
        return response.get("Item", {})
    except ClientError as e:
        LOGGER.error(f"Error fetching Profile for user_id: {user_id}.\n  Error: {str(e)}")
        return {}


def get_doctor_association(user_id, group_id):
    try:
        ddb_table = DYNAMODB_CLIENT.Table(USER_DOCTOR_ASSOCIATION_TABLE)
        response = ddb_table.get_item(Key={"userId": user_id, "groupId": group_id})
        return response.get("Item", {})
    except ClientError as e:
        LOGGER.error(f"Error fetching Doctor Association for userId: {user_id}, groupId: {group_id}.\n  Error: {str(e)}")
        return {}


def get_health_insurance_info(user_id, group_id):
    try:
        table = DYNAMODB_CLIENT.Table(USER_PATIENT_ID_ASSOCIATION_TABLE_NAME)
        response = table.get_item(Key={"userId": user_id, "groupId": group_id})
        return response.get("Item", {})
    except ClientError as e:
        LOGGER.error(
            f"Error fetching Health Insurance Info for user_id: {user_id}, group_id: {group_id}.\n  Error: {str(e)}")
        return {}


def get_secrets(secret_key):
    secrets_client = boto3.client(
        "secretsmanager", region_name=os.environ.get("AWS_REGION")
    )
    response = secrets_client.get_secret_value(SecretId=secret_key)
    return json.loads(response["SecretString"])


def get_symptom_list(user_id, start_ts_ms, end_ts_ms) -> List[str]:
    table = DYNAMODB_CLIENT.Table(SYMPTOMS_TABLE_NAME)

    key_condition_expression = Key("userId").eq(user_id)
    filter_expression = Attr("timestamp").between(start_ts_ms, end_ts_ms)

    items = []

    response = table.query(
        KeyConditionExpression=key_condition_expression,
        FilterExpression=filter_expression,
    )
    items.extend(response.get("Items", []))
    while "LastEvaluatedKey" in response:
        response = table.query(
            KeyConditionExpression=key_condition_expression,
            FilterExpression=filter_expression,
            ExclusiveStartKey=response["LastEvaluatedKey"],
        )
        items.extend(response.get("Items", []))

    symptoms = {}
    symptom_count = 0

    for item in items:
        # Cardiologs limit
        if symptom_count >= 2000:
            break

        ts = (int(item["timestamp"]) - start_ts_ms) // 1000
        ts = max(0, ts)

        if "symptom" in item:
            symptom_str = item["symptom"]
        if "symptoms" in item:
            symptom_str = ";".join(s["symptom"] for s in item["symptoms"] if "symptom" in s)

        if not symptom_str:
            continue

        if ts not in symptoms:
            symptoms[ts] = []

        symptoms[ts].append(symptom_str)

        symptom_count += 1

    symptom_list = [f"{x}${';'.join(y)}" for x, y in symptoms.items()]
    return symptom_list
