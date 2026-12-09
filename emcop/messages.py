from __future__ import annotations

BASE_TASKS = ("detection", "segmentation")


TASKS = (*BASE_TASKS, "motion")


MOTION_GROUP_COUNT = 16


MOTION_RATES = (0.0, 0.25, 0.5, 0.75, 1.0)


MOTION_SENDER_HEADER_BYTES = 12


# The wire record reserves 20 history slots; the predictor reads 10.
MOTION_RECORD_BYTES = 8 + 2 + 2 + 20 * 11 * 2 + 6 * 2


def motion_message_bytes(record_count: int) -> int:
    count = int(record_count)
    if count < 0:
        raise ValueError("motion record count cannot be negative")
    return 0 if count == 0 else MOTION_SENDER_HEADER_BYTES + count * MOTION_RECORD_BYTES
