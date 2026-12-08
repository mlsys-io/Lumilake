import http.cookiejar
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import aiohttp
import requests
from requests.adapters import HTTPAdapter
from requests.models import Response as SyncHTTPResponse
from urllib3.util.retry import Retry

from lumilake import envs

_DEFAULT_TIMEOUT = envs.LUMILAKE_HTTP_TIMEOUT_SECONDS

# The server runs two event loops, each with its own default executor capped at min(32,
# cpu_count + 4) threads, and a call holds one connection.
_POOL = HTTPAdapter(
    pool_maxsize=32,
    # Every call through the sync helpers is a read or an idempotent blob PUT, so one
    # connection retry covers a keep-alive close racing reuse.
    max_retries=Retry(
        total=1,
        connect=1,
        read=1,
        status=0,
        allowed_methods=None,
        raise_on_status=False,
    ),
)
_SESSION = requests.Session()
_SESSION.cookies.set_policy(http.cookiejar.DefaultCookiePolicy(allowed_domains=[]))
_SESSION.mount("http://", _POOL)
_SESSION.mount("https://", _POOL)

__all__ = [
    "AsyncHTTPResponse",
    "SyncHTTPResponse",
    "request",
    "get",
    "post",
    "get_json",
    "post_json",
    "arequest",
    "aget",
    "apost",
    "aget_json",
    "apost_json",
]


@dataclass(slots=True)
class AsyncHTTPResponse:
    status: int
    headers: Mapping[str, str]
    content: bytes
    url: str

    def raise_for_status(self) -> None:
        if 400 <= self.status:
            snippet = self.content[:200].decode(errors="replace")
            raise RuntimeError(f"HTTP {self.status} Error for {self.url}: {snippet}")

    async def text(self, encoding: str | None = None) -> str:
        if encoding is None:
            encoding = "utf-8"
        return self.content.decode(encoding, errors="replace")

    async def json(self) -> Any:
        return json.loads(self.content.decode(errors="replace"))


# ---------------- Sync helpers -----------------


def request(method: str, url: str, **kwargs) -> requests.Response:
    timeout = kwargs.pop("timeout", _DEFAULT_TIMEOUT)
    kwargs.setdefault("allow_redirects", False)
    return _SESSION.request(method.upper(), url, timeout=timeout, **kwargs)


def get(url: str, **kwargs) -> requests.Response:
    timeout = kwargs.pop("timeout", _DEFAULT_TIMEOUT)
    kwargs.setdefault("allow_redirects", False)
    return _SESSION.get(url, timeout=timeout, **kwargs)


def post(url: str, **kwargs) -> requests.Response:
    timeout = kwargs.pop("timeout", _DEFAULT_TIMEOUT)
    kwargs.setdefault("allow_redirects", False)
    return _SESSION.post(url, timeout=timeout, **kwargs)


def get_json(url: str, json: Any = None, **kwargs) -> Any:
    resp = get(url, json=json, **kwargs)
    resp.raise_for_status()
    return resp.json()


def post_json(url: str, json: Any = None, **kwargs) -> Any:
    resp = post(url, json=json, **kwargs)
    resp.raise_for_status()
    return resp.json()


# ---------------- Async helpers -----------------


async def arequest(method: str, url: str, **kwargs) -> AsyncHTTPResponse:
    kwargs.setdefault("timeout", _DEFAULT_TIMEOUT)
    kwargs.setdefault("allow_redirects", False)
    async with aiohttp.ClientSession() as session:
        async with session.request(method.upper(), url, **kwargs) as resp:
            content = await resp.read()
            return AsyncHTTPResponse(
                status=resp.status,
                headers=dict(resp.headers),
                content=content,
                url=str(resp.url),
            )


async def aget(url: str, **kwargs) -> AsyncHTTPResponse:
    return await arequest("GET", url, **kwargs)


async def apost(url: str, **kwargs) -> AsyncHTTPResponse:
    return await arequest("POST", url, **kwargs)


async def aget_json(url: str, json: Any = None, **kwargs) -> Any:
    resp = await aget(url, json=json, **kwargs)
    resp.raise_for_status()
    return await resp.json()


async def apost_json(url: str, json: Any = None, **kwargs) -> Any:
    resp = await apost(url, json=json, **kwargs)
    resp.raise_for_status()
    return await resp.json()
