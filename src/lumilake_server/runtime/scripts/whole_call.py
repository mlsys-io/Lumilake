from collections.abc import Callable
from typing import Any


def wrap(
    memo: Callable[[], Any],
    plan: list[Any],
    entry: Callable[[dict[str, str]], Any],
) -> Callable[[dict[str, str]], Any]:
    def reusing(inputs: dict[str, str]) -> Any:
        return memo().whole(plan, inputs, lambda: entry(inputs))

    return reusing
