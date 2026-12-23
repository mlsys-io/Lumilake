"""Plugin installation inside the warm optimizer process."""

import asyncio
import importlib
import inspect
from contextlib import AbstractAsyncContextManager
from typing import Any

import lumid_hooks

import lumilake_server.hooks as server_hooks
from lumilake import envs
from lumilake.log import init_child_logger

_logger = init_child_logger("OptimizerSubprocess")


async def _resolve_install(install: Any) -> Any:
    installed = install()
    if isinstance(installed, AbstractAsyncContextManager):
        return await installed.__aenter__()
    if inspect.isawaitable(installed):
        return await installed
    return installed


def install_plugins_sync() -> None:
    """Run each plugin's ``install()`` once in the warm optimizer process.

    Supports sync, awaitable, and async-context-manager install shapes.
    ``__aexit__`` is not invoked so registrations persist for the process
    lifetime. Returned bindings are registered via ``hooks.register()``,
    including OptimizerProviders; a ``None`` return or a value that does not
    satisfy ``HookBindings`` is skipped.
    """
    for plugin_name in envs.LUMILAKE_PLUGINS:
        try:
            module = importlib.import_module(plugin_name)
        except Exception as exc:
            _logger.error("plugin %r import failed: %s", plugin_name, exc)
            continue
        install = module.__dict__.get("install")
        if not callable(install):
            _logger.warning("plugin %r has no install(); skipping", plugin_name)
            continue
        try:
            bindings = asyncio.run(_resolve_install(install))
        except Exception as exc:
            _logger.error("plugin %r install() failed: %s", plugin_name, exc)
            continue
        if bindings is not None and isinstance(bindings, lumid_hooks.HookBindings):
            try:
                server_hooks.register(bindings)
            except Exception as exc:
                _logger.warning(
                    "plugin %r bindings registration failed: %s", plugin_name, exc
                )
                continue
        elif bindings is not None:
            _logger.warning(
                "plugin %r install() returned %r which does not satisfy HookBindings;"
                " skipping registration",
                plugin_name,
                type(bindings).__name__,
            )
        _logger.info("plugin %r installed", plugin_name)
