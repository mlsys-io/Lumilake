"""The shared fixture plugins the test suite loads."""

pytest_plugins = [
    "tests.support.env_before_import",
    "tests.support.http_client_cache",
    "tests.support.anyio",
    "tests.support.env",
    "tests.support.hooks",
    "tests.support.lumid_envs",
    "tests.support.data_profile",
    "tests.support.optimizer_providers",
    "tests.support.task_runtime",
]
