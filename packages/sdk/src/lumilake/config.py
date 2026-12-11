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

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    ValidationError,
    field_validator,
)

from .errors import ConfigInvalidError, ConfigNotFoundError

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_DIR = Path.home() / ".lumilake"
DEFAULT_CONFIG_PATH = DEFAULT_CONFIG_DIR / "config.toml"


class LumilakeConfig(BaseModel):
    """SDK configuration, validated once at the file and env boundary."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    base_url: StrictStr = Field(min_length=1)
    api_key: StrictStr | None = None

    @field_validator("api_key")
    @classmethod
    def _blank_is_none(cls, value: str | None) -> str | None:
        return value or None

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
            field = ".".join(str(part) for part in error["loc"])
            message = f"Invalid config: {field}: {error['msg']}"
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
