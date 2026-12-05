"""Generated-source programs for standalone python tasks.

Each program is a real module with quoted ``__NAME__`` slots. The server never
imports one: :func:`~lumilake_server.runtime.scripts.render.program` reads its
text and splices in the shared runtime-mount preamble, and ``render`` fills the
slots so the emitted task source is one standalone script.
"""
