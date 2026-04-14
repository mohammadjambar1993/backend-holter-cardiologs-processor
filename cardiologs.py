from datetime import datetime
import json
import os.path
import pytz
from time import time
from typing import Dict

import requests
from requests.auth import HTTPBasicAuth

from aws_audit_operations import update_holter_request_table
from aws_supporting_functions import (
    get_health_insurance_info,
    get_profile_info,
    get_secrets,
    get_symptom_list,
    get_doctor_association
)

from environment import (
    CARDIOLOGS_SECRET_NAME,
    LOGGER
)

# Attempt to get the webhook URL from environment variables
try:
    WEBHOOK_BASE_URI = f"https://{os.environ['WEBHOOK_URL']}/webhook"
except KeyError:
    WEBHOOK_BASE_URI = None

def cardiologs_upload(
        cardiologs_secrets: Dict,
        file_path: str,
        symptoms_list: list[str],
        message_body: Dict,
        folder_name: str
):
    try:
        files = {"file": open(file_path, "rb")}
        url = cardiologs_secrets["url"]
        if not url.endswith('/'):
            url += '/'
        api_key = cardiologs_secrets["api_key"]
        start_time_obj = datetime.fromtimestamp(int(message_body['study_start_ts_ms'] / 1000))
        end_time_obj = datetime.fromtimestamp(int(message_body['study_end_ts_ms'] / 1000))
        timezone = message_body['timezone']
        exam_start_date = start_time_obj.astimezone(tz=pytz.timezone(timezone)).strftime("%Y-%m-%d")
        exam_start_time = start_time_obj.astimezone(tz=pytz.timezone(timezone)).strftime("%H:%M:%S")
        exam_end_date = end_time_obj.astimezone(tz=pytz.timezone(timezone)).strftime("%Y-%m-%d")
        exam_end_time = end_time_obj.astimezone(tz=pytz.timezone(timezone)).strftime("%H:%M:%S")
        data = {
            "end_of_study_date": exam_end_date,
            "end_of_study_time": exam_end_time,
            "exam_date": exam_start_date,
            "exam_start_time": exam_start_time,
            "folder": folder_name,
            "institute_name": folder_name,
            "patient_events[]": symptoms_list,
            "patient_first_name": message_body.get("first_name", ""),
            "patient_last_name": message_body.get("last_name", ""),
            "study_id": message_body.get("study_id", "")
        }

        # Conditionally add patient data
        if message_body.get("date_of_birth", None):
            data["patient_birth_date"] = message_body["date_of_birth"]
        if message_body.get("health_insurance_number", None):
            data["patient_id"] = message_body["health_insurance_number"]
        if message_body.get("sex", None):
            data['patient_sex'] = message_body['sex']

        if message_body.get("doctor_name", None):
            data['referrer_name'] = message_body['doctor_name']

        if WEBHOOK_BASE_URI:
            # If WEBHOOK_BASE_URI is set, add processing and report callback URLs
            # This is used to notify the system when the processing is done
            # and when the report is ready
            # The holter_id is the request id from the message body
            holter_id = message_body['id']
            data['processing_callback_url'] = f"{WEBHOOK_BASE_URI}/processing/{holter_id}"
            data['report_callback_url'] = f"{WEBHOOK_BASE_URI}/report/{holter_id}"

        LOGGER.info(f"Cardiologs upload data: {data}")

        resp = requests.post(
            url=f"{url}ecg",
            auth=HTTPBasicAuth(api_key, None), files=files, data=data
        )

        if resp.status_code != 200:
            msg = resp.json()["message"] if resp.status_code == 400 else resp.text
            raise ValueError(
                "Request failed with code {}: {}".format(resp.status_code, msg)
            )
        LOGGER.info(f"Cardiologs upload response: {resp.json()}")

        update_holter_request_table(
            request_id=message_body['id'],
            field='holter_uploaded_timestamp',
            value=int(time() * 1000)
        )

        ecg_id = resp.json()["ecg_id"]
        update_holter_request_table(
            request_id=message_body['id'],
            field='holter_response_ecg_id',
            value=ecg_id
        )

        update_holter_request_table(
            request_id=message_body['id'],
            field='processing_status',
            value='SUCCESS'
        )

        update_holter_request_table(
            request_id=message_body['id'],
            field='request_status_message',
            value='Holter Uploaded Successfully'
        )

        return ecg_id
    except Exception as e:
        LOGGER.info(
            f"Error uploading to Cardiologs for user_id: {message_body['user_id']}. {str(e)}"
        )
        update_holter_request_table(
            request_id=message_body['id'],
            field='request_status_message',
            value='Error Uploading Holter Study'
        )


def create_folder(cardiologs_secrets, folder_name) -> bool:
    """
    This function creates a folder in Cardiologs.

    This function may not return True, especially if the folder has already been created. This is OK.

    :param cardiologs_secrets: Cardiologs API key and URL
    :param folder_name: Name of the folder to be created

    :return: True if folder is created successfully, False otherwise
    """
    url = cardiologs_secrets["url"]
    api_key = cardiologs_secrets["api_key"]
    data = {'name': folder_name, 'users': []}
    try:
        resp = requests.post(
            url=f"{url}folder",
            auth=HTTPBasicAuth(api_key, None),
            data=data
        )
        if resp.status_code != 200:
            return False
    except Exception as e:
        LOGGER.info(f"Error creating folder: {str(e)}")
        return False

    return True


def upload(message_body, file_path):
    study_start_ts_ms = message_body.get("study_start_ts_ms")
    study_end_ts_ms = message_body.get("study_end_ts_ms")
    user_id = message_body.get("user_id")

    # This is NOT the Myant StudyID
    message_body['study_id'] = f"{user_id}_{study_start_ts_ms}_{study_end_ts_ms}"

    group_object = message_body["group"]

    profile = get_profile_info(user_id)
    if profile:
        sex = profile.get('sex', '').lower()
        message_body['sex'] = sex if sex in ['male', 'female'] else ''
        date_of_birth = profile.get('dateOfBirth', '')
        if date_of_birth:
            date_of_birth = date_of_birth.split('T')[0]
        message_body['date_of_birth'] = date_of_birth
    else:
        LOGGER.error(f"Profile not found for user: {user_id}")
        message_body['sex'] = ''
        message_body['date_of_birth'] = ''

    health_insurance = get_health_insurance_info(user_id, message_body.get("group_id"))
    try:
        data_obj = json.loads(health_insurance["data"])
        health_insurance_number = data_obj.get('number', '') + data_obj.get('digit', '')
        health_insurance_number = health_insurance_number.upper()
    except Exception as e:
        LOGGER.error(f"Error parsing Health Insurance Info: {str(e)}. Setting default")
        health_insurance_number = ""

    message_body['health_insurance_number'] = health_insurance_number

    folder_name = group_object.get("name", "default")
    timezone = group_object.get("timezone", "US/Eastern")
    if timezone not in pytz.all_timezones:
        LOGGER.error(f"Invalid timezone: {timezone} for Group: {folder_name}")
        timezone = "US/Eastern"

    message_body['timezone'] = timezone
    LOGGER.info(f"Setting Timezone to: {timezone}")

    group_id = message_body["group_id"]
    doctor_association_obj = get_doctor_association(user_id, group_id)
    if doctor_association_obj:
        doctor_id = doctor_association_obj.get('docUserId', None)
        if doctor_id:
            doctor_profile = get_profile_info(doctor_id)
            if doctor_profile:
                message_body['doctor_name'] = doctor_profile.get('displayName', 'N/A')

    LOGGER.info("Fetching Symptoms")
    symptoms_list = get_symptom_list(user_id, study_start_ts_ms, study_end_ts_ms)
    LOGGER.info(f"Symptoms found: {symptoms_list}")
    LOGGER.info(f"Uploading to Cardiologs: {file_path=}")
    cardiologs_secrets = get_secrets(CARDIOLOGS_SECRET_NAME)
    create_folder(
        cardiologs_secrets,
        folder_name
    )

    cardiologs_upload(
        cardiologs_secrets,
        file_path,
        symptoms_list,
        message_body,
        folder_name
    )
