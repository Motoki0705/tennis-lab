"""Errors safe to show outside private state."""


class BoardError(ValueError):
    """A configuration, storage or consistency failure without private details."""


class SchemaMigrationRequired(BoardError):
    """The reader found a known older schema."""


class QuestionAlreadyAnswered(BoardError):
    """The direct answer was already saved for this question."""
