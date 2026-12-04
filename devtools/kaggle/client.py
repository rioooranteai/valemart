"""Kaggle API: resolve the signed download URL of a competition archive.

Kaggle's ``DownloadDataFiles`` endpoint answers with a redirect to a signed storage URL
for the whole archive (~30 GB for H&M). The URL expires after a while;
``SignedArchiveUrl.refresh()`` asks for a new one.

Two Kaggle quirks, found the hard way: the legacy ``/api/v1/competitions/.../download``
route answers 404, and the new endpoint answers 404 too when the request has no
``User-Agent``.
"""

from __future__ import annotations

import threading

import requests

from devtools.settings import DevtoolsSecrets

DOWNLOAD_URL = "https://api.kaggle.com/v1/competitions.CompetitionApiService/DownloadDataFiles"
_USER_AGENT = "kaggle-api/v2.2.5"
_REDIRECTS = (301, 302, 303, 307, 308)


class KaggleError(RuntimeError):
    """Kaggle refused the request; the message says what to do."""


class _Bearer(requests.auth.AuthBase):
    def __init__(self, token: str) -> None:
        self._token = token

    def __call__(self, request: requests.PreparedRequest) -> requests.PreparedRequest:
        request.headers["Authorization"] = f"Bearer {self._token}"
        return request


def kaggle_auth(secrets: DevtoolsSecrets) -> requests.auth.AuthBase | tuple[str, str]:
    """Pick the credentials: the API token if set, else username + key.

    Raises:
        KaggleError: When no credentials are configured.
    """
    if secrets.KAGGLE_API_TOKEN:
        return _Bearer(secrets.KAGGLE_API_TOKEN)
    if secrets.KAGGLE_USERNAME and secrets.KAGGLE_KEY:
        return secrets.KAGGLE_USERNAME, secrets.KAGGLE_KEY
    raise KaggleError("Set KAGGLE_API_TOKEN (or KAGGLE_USERNAME and KAGGLE_KEY) in .env.")


class SignedArchiveUrl:
    """The current signed URL of a competition archive; thread-safe refresh.

    Args:
        competition: Competition slug.
        secrets: Kaggle credentials.
    """

    def __init__(self, competition: str, secrets: DevtoolsSecrets) -> None:
        self._competition = competition
        self._auth = kaggle_auth(secrets)
        self._lock = threading.Lock()
        self.url = ""
        self.refresh()

    def refresh(self) -> None:
        """Ask Kaggle for a fresh signed URL.

        Raises:
            KaggleError: On 401 (bad credentials), 403 (rules not accepted) or any other
                non-redirect answer.
        """
        with self._lock:
            response = requests.post(
                DOWNLOAD_URL,
                json={"competitionName": self._competition},
                headers={"User-Agent": _USER_AGENT},
                auth=self._auth,
                allow_redirects=False,
                timeout=60,
            )
        if response.status_code in _REDIRECTS:
            self.url = response.headers["Location"]
            return
        if response.status_code == 401:
            raise KaggleError("Kaggle rejected the credentials (401).")
        if response.status_code == 403:
            raise KaggleError(
                "Kaggle answered 403: accept the competition rules at "
                f"https://www.kaggle.com/competitions/{self._competition}/rules"
            )
        raise KaggleError(f"Kaggle answered {response.status_code}: {response.text[:200]}")
