"""Set the identity-provider switch before any plugin imports the server.

pytest imports every ``pytest_plugins`` entry before it calls
``pytest_configure``, and ``lumilake.envs`` reads this variable once at import.
This module is listed first so the value is in place for the rest.
"""

import os

os.environ["LUMILAKE_REQUIRE_IDENTITY_PROVIDER"] = ""
