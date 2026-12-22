import datetime
import re
from uuid import UUID

import pytest
from hypothesis import given
from hypothesis import strategies as st
from vxl_records import acq_id_for, new_image_id, resolve_subject

# 20:05:06 on 4 March at UTC-5, so IDs must carry 01:05:06 on 5 March UTC.
CREATED_AT = datetime.datetime(2026, 3, 4, 20, 5, 6, tzinfo=datetime.timezone(datetime.timedelta(hours=-5)))
SAFE_SUBJECT = re.compile(r"[A-Za-z0-9._-]{1,200}")


def test_resolve_subject_safe_entry_is_recorded_as_entered() -> None:
    assert resolve_subject("brain42.left_A-1", created_at=CREATED_AT) == ("brain42.left_A-1", None)


def test_resolve_subject_unsafe_entry_is_converted_and_kept_as_entered() -> None:
    subject_id, entered = resolve_subject(" brain 42/left ", created_at=CREATED_AT)

    assert subject_id == "brain-42-left", "each run of other characters becomes one dash"
    assert entered == " brain 42/left "


def test_resolve_subject_long_entry_is_cut_to_200_characters() -> None:
    assert resolve_subject("a" * 250, created_at=CREATED_AT)[0] == "a" * 200


@pytest.mark.parametrize(
    ("entered", "kept"),
    [
        (None, None),
        ("", None),
        ("   ", None),
        ("...", "..."),
        ("???", "???"),
        (" -- ", " -- "),
        ("-" * 200 + "a", "-" * 200 + "a"),
    ],
)
def test_resolve_subject_entry_without_a_letter_or_digit_gets_its_own_dated_placeholder(
    entered: str | None, kept: str | None
) -> None:
    first, first_entered = resolve_subject(entered, created_at=CREATED_AT)
    second, _ = resolve_subject(entered, created_at=CREATED_AT)

    assert re.fullmatch(r"unknown-20260305-010506-[0-9a-f]{12}", first)
    assert first_entered == kept, "whatever was typed is kept beside the placeholder"
    assert first != second, "unrelated runs must not share a placeholder subject"


@given(st.text(max_size=400))
def test_resolve_subject_any_entry_gives_a_safe_id_that_resolves_to_itself(entered: str) -> None:
    subject_id, _ = resolve_subject(entered, created_at=CREATED_AT)

    assert SAFE_SUBJECT.fullmatch(subject_id)
    assert re.search(r"[A-Za-z0-9]", subject_id), "an ID of punctuation alone names nothing"
    assert resolve_subject(subject_id, created_at=CREATED_AT) == (subject_id, None)


def test_acq_id_for_is_the_utc_start_time_and_the_start_of_the_uuid() -> None:
    acquisition_id = UUID("0f1e2d3c-4b5a-4978-8695-a4b3c2d1e0f9")

    assert acq_id_for(acquisition_id, CREATED_AT) == "acq-20260305-010506-0f1e2d3c4b5a"


def test_new_image_id_is_dated_in_utc_and_random() -> None:
    first, second = new_image_id(CREATED_AT), new_image_id(CREATED_AT)

    assert re.fullmatch(r"img-20260305-010506-[0-9a-f]{12}", first)
    assert first != second
