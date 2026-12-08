"""Case-sensitive substring checks for a request's private values."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable

_INDEX_BATCH = 32


class _SubstringIndex:
    """Aho–Corasick trie with failure links to the longest known suffix."""

    def __init__(self, values: Iterable[str]) -> None:
        self.edges: list[dict[str, int]] = [{}]
        self.failures = [0]
        self.matches = [False]
        for value in values:
            node = 0
            for char in value:
                child = self.edges[node].get(char)
                if child is None:
                    child = len(self.edges)
                    self.edges[node][char] = child
                    self.edges.append({})
                    self.failures.append(0)
                    self.matches.append(False)
                node = child
            self.matches[node] = True

        pending = deque(self.edges[0].values())
        while pending:
            node = pending.popleft()
            for char, child in self.edges[node].items():
                suffix = self.failures[node]
                while suffix and char not in self.edges[suffix]:
                    suffix = self.failures[suffix]
                suffix = self.edges[suffix].get(char, 0)
                self.failures[child] = suffix
                self.matches[child] |= self.matches[suffix]
                pending.append(child)

    def search(self, text: str) -> bool:
        node = 0
        for char in text:
            while node and char not in self.edges[node]:
                node = self.failures[node]
            node = self.edges[node].get(char, 0)
            if self.matches[node]:
                return True
        return False


class LiteralMatcher:
    """Index literals once, checking new run identities as soon as they arrive."""

    def __init__(self, values: Iterable[str] = ()) -> None:
        self._values = {value for value in values if value}
        self._pending: set[str] = set()
        self._index: _SubstringIndex | None = None
        self._additions: set[str] = set()
        self._extra_index: _SubstringIndex | None = None

    def add(self, *values: str) -> None:
        added = {value for value in values if value} - self._values
        self._values.update(added)
        self._pending.update(added)

    def search(self, text: str) -> bool:
        if len(self._values) <= _INDEX_BATCH:
            return any(value in text for value in self._values)
        if self._index is None:
            self._index = _SubstringIndex(self._values)
            self._pending.clear()
        elif len(self._pending) >= _INDEX_BATCH:
            # Most values come from the opening registry snapshot. Keep that
            # trie and only rebuild the smaller index for newly observed runs.
            self._additions.update(self._pending)
            self._extra_index = _SubstringIndex(self._additions)
            self._pending.clear()
        return (
            self._index.search(text)
            or (self._extra_index is not None and self._extra_index.search(text))
            or any(value in text for value in self._pending)
        )
