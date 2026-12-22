"""Subject, acquisition and image identifiers written into acquisition records.

Downstream tools that track images across processing steps key on these, so the forms are fixed:
``<prefix>-<UTC YYYYMMDD-HHMMSS>-<12 hex>``.
"""

import datetime
import re
import secrets
from uuid import UUID

_SUBJECT_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")
_SUBJECT_MAX_LENGTH = 200
_LETTER_OR_DIGIT = re.compile(r"[A-Za-z0-9]")


def _stamp(at: datetime.datetime) -> str:
    return at.astimezone(datetime.UTC).strftime("%Y%m%d-%H%M%S")


def new_image_id(at: datetime.datetime) -> str:
    """Mint the ID of an image first stored at ``at``: ``img-<UTC time>-<12 random hex>``."""
    return f"img-{_stamp(at)}-{secrets.token_hex(6)}"


def acq_id_for(acquisition_id: UUID, started_at: datetime.datetime) -> str:
    """The ``acq-<UTC start time>-<12 hex>`` form of an acquisition's UUID.

    Nothing new is minted: the hex is the start of ``acquisition_id``, so the same run always gets the same ID.
    """
    # A version-4 UUID's first 12 hex digits are all random; the version digit is the 13th.
    return f"acq-{_stamp(started_at)}-{acquisition_id.hex[:12]}"


def resolve_subject(entered: str | None, *, created_at: datetime.datetime) -> tuple[str, str | None]:
    """Turn the operator's subject entry into an ID that fits ``[A-Za-z0-9._-]{1,200}``.

    Surrounding whitespace is dropped, each run of other characters becomes ``-``, and the result is cut to
    200 characters; for example ``"brain 42/left"`` becomes ``"brain-42-left"``. An entry that leaves no
    letter or digit (empty, ``"..."``, ``"???"``) counts as missing and gets the placeholder
    ``unknown-<UTC created_at>-<12 random hex>``, so unrelated runs without a subject never share one.

    Args:
        entered: The subject as typed, or ``None`` when nothing was entered.
        created_at: The acquisition's creation time, which dates a placeholder.

    Returns:
        The subject ID, then the entry as typed when it is not what was recorded (``None`` otherwise).
    """
    typed = entered or ""
    subject_id = _SUBJECT_UNSAFE.sub("-", typed.strip())[:_SUBJECT_MAX_LENGTH]
    if _LETTER_OR_DIGIT.search(subject_id) is None:
        subject_id = f"unknown-{_stamp(created_at)}-{secrets.token_hex(6)}"
    return subject_id, typed if typed.strip() and typed != subject_id else None
