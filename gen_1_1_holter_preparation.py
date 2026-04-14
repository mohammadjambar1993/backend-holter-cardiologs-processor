import os
from datetime import datetime, timezone

from numpy import float32

import logging
from environment import (
    LOGGER
)

from mlabs.holter_processing import CardiologsHolterProcessor, CardiologsHolterParameters, DropGen1Inconsistency

def main_process(filepaths_iter, save_path, frequency, user_id=None, start_time=None):
    # make sure that the save directory exists
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    if start_time:
        if isinstance(start_time, datetime):
            if start_time.tzinfo is None:
                start_time = start_time.replace(tzinfo=timezone.utc)
        else:
            start_time = datetime.fromtimestamp(int(start_time / 1000), tz=timezone.utc)

    # silences timestamp inconsistency warning
    logging.getLogger(
        "mlabs.parsers.factories.general_factories.iterator_factories.gen1_iterator_factory"
    ).addFilter(DropGen1Inconsistency())

    cardiologs_parameters = CardiologsHolterParameters(notch_freq=frequency, target_dtype=float32, good_quality_pass_frac=0)
    cardiologs_processor = CardiologsHolterProcessor(parameters=cardiologs_parameters, start_datetime=start_time)
    try:
        next(cardiologs_processor.process_holter_session_files(
            iterator_files=filepaths_iter,
            output_dir=save_path,
            user_id=user_id)
        )
        return os.path.join(save_path, cardiologs_processor.get_written_file_names()[0])
        
    except Exception as e:
        LOGGER.error(f"Failed to create holter data: {e}")
        return None
