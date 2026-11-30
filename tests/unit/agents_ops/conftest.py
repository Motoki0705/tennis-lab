"""Ops code under test runs as a development launch of this checkout."""

from tests.support.agents_ops.runtime_dev import activate
from tests.support.agents_ops.runtime_dev import (
    runtime_dev_home as runtime_dev_home,
)
from tests.support.agents_ops.runtime_dev import (
    runtime_dev_launch as runtime_dev_launch,
)

# Ops modules resolve their code root at import, during collection.
activate()
