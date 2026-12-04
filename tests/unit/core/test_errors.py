from app.core.errors import (
    NotFoundError,
    PayloadTooLarge,
    UpstreamError,
    ValemartError,
    ValidationError,
)


def test_defaults_come_from_the_class():
    err = NotFoundError()
    assert (err.code, err.http_status, err.retryable) == ("NOT_FOUND", 404, False)
    assert err.message == "Not found."
    assert err.details == {}
    assert str(err) == "Not found."


def test_code_message_details_and_retryable_can_be_overridden_per_instance():
    err = PayloadTooLarge("Photo over 10 MB.", code="IMAGE_TOO_LARGE", details={"max_mb": 10})
    assert err.code == "IMAGE_TOO_LARGE"
    assert err.message == "Photo over 10 MB."
    assert err.details == {"max_mb": 10}
    # The override does not leak to the class or other instances.
    assert PayloadTooLarge.code == "PAYLOAD_TOO_LARGE"
    assert PayloadTooLarge().code == "PAYLOAD_TOO_LARGE"


def test_upstream_errors_are_retryable_and_validation_errors_are_not():
    assert UpstreamError().retryable is True
    assert UpstreamError(retryable=False).retryable is False
    assert ValidationError().retryable is False


def test_every_error_is_a_valemart_error():
    assert issubclass(ValidationError, ValemartError)
    assert issubclass(UpstreamError, ValemartError)
