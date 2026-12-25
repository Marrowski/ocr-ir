from abc import ABC, abstractmethod
from collections.abc import Callable

from core.errors import Refused


class Step(ABC):
    accepts: frozenset[str] = frozenset()
    failures: tuple[type[Exception], ...] = (Refused,)
    graph = None
    commit_node: str | None = None
    slow = False
    in_turn = False

    def __init__(self, name: str, node: str):
        self.name, self.node = name, node

    @property
    def entry(self) -> str:
        return self.name if self.graph else self.node

    @property
    def review_node(self) -> str:
        return f"review_{self.name}"

    @property
    def wait_node(self) -> str:
        return f"wait_{self.name}"

    @property
    def first_node(self) -> str:
        return self.wait_node if self.in_turn else self.entry

    @abstractmethod
    def run(self, state: dict, write: Callable[[dict], None]) -> dict: ...

    def check(self, state: dict, values: dict) -> dict:
        return {}

    def confirm(self, state: dict) -> None:
        pass

    def nothing_to_review(self, state: dict) -> bool:
        return False

    def may_start(self, state: dict) -> bool:
        return True

    def restart(self, state: dict, update: dict, **options) -> dict:
        return update

    def commit(self, state: dict) -> dict:
        return {}

    def problem(self, error: Exception) -> str:
        return str(error)
