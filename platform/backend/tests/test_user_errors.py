"""People see plain messages; exception names, text and paths stay in the log."""
import logging

import httpx

from app import job_queue
from app.user_errors import unexpected


class _ProviderError(Exception):
    def __init__(self, status_code):
        super().__init__("secret sk-ant-api03-abcdefghijklmnopqrstuvwxyz at https://internal.example/v1")
        self.status_code = status_code
        self.body = None


def _raised(error):
    try:
        raise error
    except Exception as caught:  # noqa: BLE001
        return caught


def _plain(message):
    for leak in ("ValueError", "KeyError", "Traceback", ".py", "sk-ant", "internal.example", "Exception"):
        assert leak not in message, message


def test_an_unexpected_failure_names_the_table_and_run_but_not_the_error():
    message = job_queue.run_failure(_raised(ValueError("Duplicate row keys: member:000123")),
                                    "Generating Member records (100/200 rows)", "6825d97e-1234-4bcd-9e00-000000000000")
    assert message == ("Something went wrong while generating the Member table. "
                       "Try again; if it keeps happening, report run 6825d97e.")
    _plain(message)


def test_known_failures_say_what_to_do():
    assert "rate limit" in job_queue.run_failure(_raised(_ProviderError(429)), None, "j")
    assert "didn't answer" in job_queue.run_failure(_raised(httpx.ConnectTimeout("boom")), None, "j")
    assert "out of memory" in job_queue.run_failure(_raised(MemoryError()), None, "j")
    assert "Connections" in job_queue.run_failure(_raised(_ProviderError(401)), None, "j")
    for message in (job_queue.run_failure(_raised(KeyError("x")), "Evaluating", "j"),):
        assert message.startswith("Something went wrong while generating this run.")
        _plain(message)


def test_unexpected_gives_a_reference_that_is_in_the_log(caplog):
    error = _raised(KeyError("member_email sk-ant-api03-abcdefghijklmnopqrstuvwxyz"))
    with caplog.at_level(logging.WARNING, logger="app.errors"):
        message = unexpected("saving the chat", error)
    reference = message.rsplit(" ", 1)[-1].rstrip(".")
    assert message.startswith("Something went wrong while saving the chat. Try again;")
    _plain(message)
    logged = caplog.text
    assert reference in logged and "KeyError" in logged and "test_user_errors.py" in logged
    assert "sk-ant" not in logged and "member_email" not in logged  # the error's own text isn't logged
