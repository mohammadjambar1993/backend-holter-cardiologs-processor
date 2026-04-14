import logging
from os import environ

logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger(__name__)
LOGGER.setLevel('INFO')

# Constants for AWS and application configuration
AWS_BASE_ECG_TABLE_NAME = environ['AWS_BASE_ECG_TABLE_NAME']
AWS_REGION = environ["AWS_REGION"]
AWS_PRODUCTION_REGION = "ca-central-1"
CARDIOLOGS_SECRET_NAME = "philips/cardiologs-api/{}".format(
    "production" if AWS_REGION == AWS_PRODUCTION_REGION else "staging"
)
DEFAULT_FREQUENCY = 60
ENV = environ.get("env", "dev")
AWS_HOLTER_BUCKET = f"skiin-app-{ENV}-holter"
FREQUENCY_KEY = 'frequency'
GEN10_FIRMWARE_GENERATION = 1.0
GEN11_FIRMWARE_GENERATION = 1.1
HOLTER_CARDIOLOGS_SQS = environ["HOLTER_CARDIOLOGS_SQS"]
HOLTER_REQUESTS_TABLE = environ["HOLTER_REQUESTS_TABLE"]
PROCESSING_REGION_CANADA = "CA"
PROFILE_TABLE_NAME = "{}Profile".format("Prod-" if AWS_REGION == AWS_PRODUCTION_REGION else "")
SQS_VISIBILITY_TIMEOUT_SECONDS = environ.get("SQS_VISIBILITY_TIMEOUT_SECONDS")
SYMPTOMS_TABLE_NAME = "{}SymptomLog".format("Prod-" if AWS_REGION == AWS_PRODUCTION_REGION else "")
USERGROUP_TABLE_NAME = "Group"
USER_DOCTOR_ASSOCIATION_TABLE = "UserDoctorAssociation"
USER_PATIENT_ID_ASSOCIATION_TABLE_NAME = "UserPatientIDAssociation"

# Processing-specific Values
SAMPLING_RATE_INPUT = 320
SAMPLING_RATE_OUTPUT = 300
MISSING_SAMPLES_THRESHOLD = 30 * 60 * 1000
HP_OPTION = 1
