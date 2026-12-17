from typing import Any


def wrap(memo: Any, plan: list[Any], entry: Any) -> Any:
    return lambda inputs: memo().whole(plan, inputs, lambda: entry(inputs))
