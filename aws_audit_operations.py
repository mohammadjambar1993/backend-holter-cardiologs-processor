import boto3
from botocore.exceptions import ClientError


from environment import (
    AWS_REGION,
    HOLTER_REQUESTS_TABLE,
    LOGGER
)


def update_holter_request_table(
    request_id: str,
    field: str,
    value: str | int,
) -> bool:
    """
    Update the Holter Request table with the given Holter Request Audit object.
    :param request_id: The Holter Request ID to update.
    :param field: The Holter Request table field to update.
    :param value: The value to update the field with.
    """

    resource = boto3.resource("dynamodb", region_name=AWS_REGION)
    table = resource.Table(HOLTER_REQUESTS_TABLE)

    try:
        table.update_item(
            Key={
                "id": request_id,
            },
            UpdateExpression=f"set {field}=:newValue",
            ExpressionAttributeValues={":newValue": value},
            ReturnValues="UPDATED_NEW",
        )
        LOGGER.info(f"HolterRequests: Updated item in DynamoDB: {field}={value}")
        return True
    except ClientError as e:
        LOGGER.info(f"Error: {e}")
        return False


def bulk_update_holter_request_table(request_id: str, data: dict) -> bool:
    """
    Update multiple fields in the Holter Request table with the given data.
    :param request_id: The Holter Request ID to update.
    :param data: A dictionary containing the fields and their corresponding values to update.
    """
    resource = boto3.resource("dynamodb", region_name=AWS_REGION)
    table = resource.Table(HOLTER_REQUESTS_TABLE)

    update_expression = "set " + ", ".join([f"{key}=:{key}" for key in data.keys()])
    expression_attribute_values = {f":{key}": value for key, value in data.items()}
    try:
        table.update_item(
            Key={
                "id": request_id,
            },
            UpdateExpression=update_expression,
            ExpressionAttributeValues=expression_attribute_values,
            ReturnValues="UPDATED_NEW",
        )
        return True
    except ClientError as e:
        LOGGER.info(f"Error: {e}")
        return False
