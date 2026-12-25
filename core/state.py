from typing import Annotated, TypedDict


def merge(old: dict, new: dict) -> dict:
    return {key: value for key, value in {**(old or {}), **new}.items() if value is not None}


def add_tokens(total: list[int] | None, tokens: list[int]) -> list[int]:
    return [a + b for a, b in zip(total or [0, 0], tokens)]


class ReviewState(TypedDict, total=False):
    go: str
    passed: int
    errors: Annotated[dict[str, str], merge]
    notes: Annotated[dict[str, str], merge]
