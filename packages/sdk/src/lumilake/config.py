"""Configuration loading for the Lumilake SDK.

Supports loading from the shared CLI config file (~/.lumilake/config.toml),
environment variables, or explicit parameters.
"""

import json
import logging
import os
import tomllib
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from .errors import ConfigInvalidError, ConfigNotFoundError

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_DIR = Path.home() / ".lumilake"
DEFAULT_CONFIG_PATH = DEFAULT_CONFIG_DIR / "config.toml"


class LumilakeConfig(BaseModel):
    """SDK configuration, validated once at the file and env boundary."""

    model_config = ConfigDict(extra="ignore")

    base_url: str
    api_key: str | None = None

    @field_validator("base_url", mode="before")
    @classmethod
    def _base_url(cls, value: Any) -> str:
        if value is None:
            raise ValueError("Missing 'base_url' in config")
        if not isinstance(value, str):
            raise ValueError("Invalid type for 'base_url' in config, expected string")
        value = value.strip()
        if not value:
            raise ValueError("Config 'base_url' cannot be empty")
        return value

    @field_validator("api_key", mode="before")
    @classmethod
    def _api_key(cls, value: Any) -> str | None:
        if isinstance(value, str):
            return value.strip() or None
        if value is not None:
            raise ValueError(
                "Invalid type for 'api_key' in config, expected string or None"
            )
        return None

    @classmethod
    def from_file(cls, path: Path = DEFAULT_CONFIG_PATH) -> Self:
        if not path.exists():
            raise ConfigNotFoundError(f"Config file not found at {path}")
        try:
            data = tomllib.loads(path.read_text())
        except tomllib.TOMLDecodeError as exc:
            raise ConfigInvalidError(
                f"Failed to parse config file {path}: {exc}"
            ) from exc
        return cls.from_mapping(data)

    @classmethod
    def from_env(cls) -> Self:
        """Reads ``LUMILAKE_BASE_URL`` and ``LUMILAKE_API_KEY``."""
        base_url = os.getenv("LUMILAKE_BASE_URL", "")
        if not base_url.strip():
            raise ConfigInvalidError("LUMILAKE_BASE_URL environment variable not set")
        return cls.from_mapping(
            {"base_url": base_url, "api_key": os.getenv("LUMILAKE_API_KEY", "")}
        )

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> Self:
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            error = exc.errors()[0]
            if error["type"] == "missing":
                raise ConfigInvalidError("Missing 'base_url' in config") from exc
            message = error["msg"].removeprefix("Value error, ")
            raise ConfigInvalidError(message) from exc

    def to_mapping(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True)

    def save(self, path: Path = DEFAULT_CONFIG_PATH) -> None:
        parent = path.parent
        parent_was_owned = parent == DEFAULT_CONFIG_DIR
        parent_existed = parent.exists()
        parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not parent_existed or parent_was_owned:
            try:
                os.chmod(parent, 0o700)
            except OSError as exc:
                logger.warning("could not chmod config dir %s: %s", parent, exc)

        data = self.to_mapping()
        # json.dumps handles TOML-compatible escaping of " and \ in values.
        body = "\n".join(f"{key} = {json.dumps(value)}" for key, value in data.items())
        if body:
            body += "\n"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, body.encode("utf-8"))
        finally:
            os.close(fd)
        os.chmod(path, 0o600)
        logger.info("saved lumilake config to %s", path)
