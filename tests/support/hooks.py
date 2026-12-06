"""Allow-all hook providers and the reset fixture the route tests share."""

import logging
from collections.abc import Iterator

import pytest
from lumid_hooks import PrincipalContext, ResourceRef

from lumilake_server import hooks

DEMO_PRINCIPAL = PrincipalContext(
    principal_id="alice",
    org_id="demo",
    external_id="alice@example.com",
    principal_type="user",
    scopes=["admin"],
)


class AllowAllIdentity:
    name = "test.identity"

    async def resolve(
        self, token: str, logger: logging.Logger
    ) -> PrincipalContext | None:
        return DEMO_PRINCIPAL.model_copy(deep=True) if token == "token" else None


class AllowAllPermissions:
    name = "test.permissions"

    async def accessible_ids(
        self,
        principal: PrincipalContext,
        kind: str,
        action: str,
        logger: logging.Logger,
    ) -> frozenset[str] | None:
        return None

    async def require(
        self,
        principal: PrincipalContext,
        resource: ResourceRef,
        action: str,
        logger: logging.Logger,
    ) -> None:
        return None


def clear_hooks() -> None:
    hooks.IDENTITY_PROVIDERS.clear()
    hooks.SUBMISSION_GUARDS.clear()
    hooks.USAGE_SINKS.clear()
    hooks.PERMISSION_CHECKERS.clear()
    hooks.RESOURCE_REGISTRARS.clear()


@pytest.fixture
def reset_hooks() -> Iterator[None]:
    """Start each test from the allow-all identity and permission hooks."""
    clear_hooks()
    hooks.IDENTITY_PROVIDERS.append(AllowAllIdentity())
    hooks.PERMISSION_CHECKERS.append(AllowAllPermissions())
    yield
    clear_hooks()


@pytest.fixture(autouse=True)
def clear_hook_state() -> Iterator[None]:
    """Start and end every test with no hook provider registered."""
    clear_hooks()
    yield
    clear_hooks()
