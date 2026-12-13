"""Server startup: reconcile helper, invoked from main.lifespan."""

import asyncio
import logging

from lumid_hooks import ResourceRef

from lumilake_server import hooks
from lumilake_server.hooks import ResourceKind
from lumilake_server.utils.job_storage import JobStorage, get_job_storage


def _all_job_refs(storage: JobStorage) -> list[ResourceRef]:
    """Every stored job as a ref; the index read is a blocking blob call."""
    return [
        ResourceRef(kind=ResourceKind.JOB.value, id=summary.job_id)
        for summary in storage.iter_summaries()
    ]


async def reconcile_registrars(logger: logging.Logger) -> None:
    """Pass all known job refs to every registrar.

    A failure in one registrar is logged and the sweep continues.
    """
    storage = get_job_storage()
    job_refs = await asyncio.to_thread(_all_job_refs, storage)
    for registrar in hooks.RESOURCE_REGISTRARS:
        try:
            await registrar.reconcile(job_refs, logger)
            logger.info(
                "ResourceRegistrar %s reconciled: kind=%s, ids=%d",
                registrar.name,
                ResourceKind.JOB.value,
                len(job_refs),
            )
        except Exception:
            logger.exception(
                "ResourceRegistrar %s reconcile failed; store left untouched.",
                registrar.name,
            )
