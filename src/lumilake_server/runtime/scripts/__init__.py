"""Generated-source programs for standalone python tasks.

Each task program is a real module in this package with quoted ``__NAME__``
slots. The server never imports one: the ``render`` module's ``program`` reads
its text and splices in the shared runtime-mount preamble and any helper module
it imports, and ``render`` fills the slots so the emitted task source is one
standalone script.
"""
