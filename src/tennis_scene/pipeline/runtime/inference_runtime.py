"""Explicit ownership of lazy inference models for one execution-plan drain."""

from __future__ import annotations

import gc
import json
import traceback
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, Literal, Protocol, TypeVar

from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.runtime.errors import is_clip_failure
from src.tennis_scene.pipeline.runtime.model_assets import file_identity
from src.utils.checksum import dual_sha256
from src.utils.inference_recording import model_event
from src.utils.io import json_value

if TYPE_CHECKING:
    from src.tennis_scene.pipeline.runtime.batching import BatchAdapter

ModelT = TypeVar("ModelT")
InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")
NodeKey = tuple[str, str]


def _clear_exception_frames(error: BaseException) -> None:
    """Drop completed-frame locals throughout a retained exception graph.

    Preserve tracebacks and the original exception structure for diagnostics.
    Causes, suppressed contexts and groups can share nodes or form cycles.
    """
    pending, seen = [error], set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        traceback.clear_frames(current.__traceback__)
        pending.extend(link for link in (current.__cause__, current.__context__) if link is not None)
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)


@dataclass(frozen=True)
class ModelKey:
    kind: str
    weights: tuple[tuple[str, str], ...]
    architecture: str
    device: str
    dtype: str
    settings: str


@dataclass(frozen=True)
class ModelDeclaration:
    """The asset and settings identity without any model lifecycle callables."""

    kind: str
    weights: tuple[tuple[str, Path], ...]
    architecture: str
    device: str
    dtype: str
    settings_json: str

    def key_with(self, digest: Callable[[Path], str]) -> ModelKey:
        return ModelKey(self.kind, tuple(sorted((name, digest(path)) for name, path in self.weights)),
                        self.architecture, self.device, self.dtype, self.settings_json)


@dataclass(frozen=True)
class ModelSpec(Generic[ModelT]):
    """A model declaration, containing no loaded weights or clip/camera state.

    Factories return an unloaded object when initialization needs cleanup on
    failure. Eager checkpoint readers may use the factory itself.
    """

    kind: str
    weights: Mapping[str, Path]
    architecture: str
    device: str
    dtype: str
    settings: Mapping[str, Any]
    factory: Callable[[], ModelT] = field(repr=False, compare=False)
    initialize: Callable[[ModelT], None] = field(default=lambda _: None, repr=False, compare=False)
    release: Callable[[ModelT], None] = field(default=lambda _: None, repr=False, compare=False)
    _settings_json: str = field(init=False, repr=False)
    _scheduling_key: tuple[Any, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        from types import MappingProxyType

        if not all((self.kind, self.architecture, self.device, self.dtype)):
            raise ValueError("Model kind, architecture, device and dtype are required")
        object.__setattr__(self, "weights", MappingProxyType(dict(self.weights)))
        settings_json = json.dumps(json_value(self.settings), sort_keys=True, separators=(",", ":"), allow_nan=False)
        object.__setattr__(self, "_settings_json", settings_json)
        object.__setattr__(self, "settings", MappingProxyType(json.loads(settings_json)))
        object.__setattr__(self, "_scheduling_key", (self.kind, self.architecture, self.device, self.dtype, settings_json,
                                                    tuple(sorted(self.weights.items()))))

    @property
    def key(self) -> ModelKey:
        return self._key_with(dual_sha256)

    def _key_with(self, digest: Callable[[Path], str]) -> ModelKey:
        # Paths locate assets but do not define model equivalence.
        return self.declaration.key_with(digest)

    @property
    def declaration(self) -> ModelDeclaration:
        return ModelDeclaration(self.kind, tuple(self.weights.items()), self.architecture,
                                self.device, self.dtype, self._settings_json)

    @property
    def scheduling_key(self) -> tuple[Any, ...]:
        """Cheap affinity hint, never used to decide model equivalence."""
        return self._scheduling_key


def model_identities(specs: Mapping[str, ModelSpec[Any] | ModelDeclaration],
                     identity: Callable[[Path], dict[str, Any]]) -> dict[str, Any]:
    """Bind effective settings and assets from runtime declarations."""
    declarations = {alias: spec.declaration if isinstance(spec, ModelSpec) else spec for alias, spec in specs.items()}
    return {alias: {"kind": spec.kind, "architecture": spec.architecture,
        "device": spec.device, "dtype": spec.dtype, "settings": json.loads(spec.settings_json),
        "assets": {name: identity(path) for name, path in spec.weights}}
        for alias, spec in declarations.items()}


class ModelEventHook(Protocol):
    """Matches C1's model_event context-manager API without importing C1."""

    def __call__(self, action: Literal["load", "unload"], model: str, *, weights: Mapping[str, Path],
                 device: str, dtype: str, instance: str) -> AbstractContextManager[Any]: ...


def release_inference_memory(device: str) -> None:
    """Drop cycles and idle CUDA allocations, without initializing CUDA."""
    import torch

    gc.collect()
    if torch.device(device).type == "cuda" and torch.cuda.is_initialized():
        with torch.cuda.device(device):
            torch.cuda.empty_cache()


@dataclass
class _OwnedModel:
    spec: ModelSpec[Any]
    value: Any
    instance: str


class ModelBorrower:
    """A node may borrow only its declared aliases, and cannot unload them."""

    def __init__(self, runtime: InferenceRuntime, node: NodeKey) -> None:
        self._runtime, self._node = runtime, node

    def borrow(self, alias: str) -> Any:
        return self._runtime.borrow(self._node, alias)

    def identity(self, alias: str) -> str:
        """Content/settings identity for evidence reuse, without loading a model."""
        return self._runtime.model_identity(self._node, alias)


class InferenceRuntime:
    """Own models until their last remaining declared node finishes.

    Undecided cache candidates consume demand but never load a model. Explicit
    load-only nodes declare no demand. A context boundary always closes residual
    ownership, including on BaseException and partial-plan drains.

    While every model runs on a GPU, the CPU only prepares and collects small
    batches, so each of its operations stays on one thread.
    """

    def __init__(self, declarations: Mapping[NodeKey, Mapping[str, ModelSpec[Any]]], *,
                 expected_assets: Mapping[NodeKey, Mapping[Path, str]] | None = None,
                 model_event: ModelEventHook | None = None,
                 cleanup: Callable[[str], None] = release_inference_memory) -> None:
        self._remaining = {node: dict(specs) for node, specs in declarations.items()}
        self._owned: dict[ModelKey, _OwnedModel] = {}
        self._keys: dict[NodeKey, dict[str, ModelKey]] = {}
        self._assets: dict[Path, tuple[tuple[int, ...], str]] = {}
        self._expected_assets = {node: dict(assets) for node, assets in (expected_assets or {}).items()}
        self._active: frozenset[NodeKey] = frozenset()
        self._closed = False
        self._load_failed = False
        self._serial = 0
        self._model_event, self._cleanup = model_event, cleanup
        devices = {spec.device for specs in self._remaining.values() for spec in specs.values()}
        self._gpu_only = bool(devices) and not any(device.startswith("cpu") for device in devices)
        self._scope = ExitStack()

    @property
    def loaded_keys(self) -> frozenset[ModelKey]:
        return frozenset(self._owned)

    @property
    def healthy(self) -> bool:
        return not self._closed and not self._load_failed

    def _key_for(self, node: NodeKey, alias: str) -> ModelKey:
        keys = self._keys.setdefault(node, {})
        if alias not in keys:
            keys[alias] = self._remaining[node][alias]._key_with(lambda path: self._declared_weight_hash(node, path))
        return keys[alias]

    def _declared_weight_hash(self, node: NodeKey, path: Path) -> str:
        digest = self._weight_hash(path)
        bound = self._expected_assets.get(node, {})
        if bound and path not in bound:
            raise ValueError(f"Model asset has no bound artifact identity: {path}")
        expected = bound.get(path)
        if expected is not None and expected != digest:
            raise ValueError(f"Model assets changed since artifact identity was bound: {path}")
        return digest

    def _has_demand(self, key: ModelKey) -> bool:
        for node, declarations in self._remaining.items():
            for alias, spec in declarations.items():
                if self._declares_key(node, alias, spec, key):
                    return True
        return False

    def _declares_key(self, node: NodeKey, alias: str, spec: ModelSpec[Any], key: ModelKey) -> bool:
        if (spec.kind, spec.architecture, spec.device, spec.dtype, spec._settings_json) != (
                key.kind, key.architecture, key.device, key.dtype, key.settings):
            return False
        # Optional branches may never borrow their declared assets. A missing
        # asset fails on borrowing, not on another model's lifetime check.
        # Existing candidates use content identity, including path copies.
        return all(path.is_file() for path in spec.weights.values()) and self._key_for(node, alias) == key

    def _weight_hash(self, path: Path) -> str:
        stat = path.stat()
        signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        cached = self._assets.get(path)
        if cached is not None and cached[0] != signature:
            raise ValueError(f"Model assets changed during the inference plan: {path}")
        if cached is None:
            # Planning already hashed this version; loading hashes it once more.
            cached = (signature, file_identity(path)["sha256"])
            self._assets[path] = cached
        return cached[1]

    def select_ready(self, ready: tuple[NodeKey, ...]) -> NodeKey:
        """Drain resident models' ready peers, CPU dependencies, then declaration order."""
        resident = self.loaded_keys
        resources = {node: {spec.scheduling_key for spec in self._remaining.get(node, {}).values()} for node in ready}
        shared = {node: {key for key in resident for alias, spec in self._remaining.get(node, {}).items()
                         if self._declares_key(node, alias, spec, key)} for node in ready}
        return min(ready, key=lambda node: (
            0 if shared[node] else 1 if not resources[node] else 2,
            len(resources[node]) - len(shared[node])))

    def batch_affinity(self, node: NodeKey, alias: str) -> tuple[Any, ...]:
        """Shortlist peers before deciding their cache status or opening sources."""
        return self._remaining[node][alias].scheduling_key

    @contextmanager
    def batch(self, nodes: Sequence[NodeKey]) -> Iterator[dict[NodeKey, ModelBorrower]]:
        """Borrow for several ready nodes; the executor retires each independently."""
        if self._closed or self._active or any(node not in self._remaining for node in nodes):
            raise RuntimeError("Cannot enter inference batch")
        self._active = frozenset(nodes)
        try:
            yield {node: ModelBorrower(self, node) for node in nodes}
        finally:
            self._active = frozenset()

    def __enter__(self) -> InferenceRuntime:
        if self._closed:
            raise RuntimeError("Inference runtime is closed")
        if self._gpu_only:
            from src.utils.threads import single_threaded_operations

            self._scope.enter_context(single_threaded_operations())
        return self

    def __exit__(self, kind: Any, error: Any, tb: Any) -> None:
        if error is not None:
            _clear_exception_frames(error)
        with self._scope:
            self.close()

    @contextmanager
    def node(self, node: NodeKey, *, continue_on_error: bool = False) -> Iterator[ModelBorrower]:
        if self._closed or self._active or node not in self._remaining:
            raise RuntimeError(f"Cannot enter inference node: {node}")
        self._active = frozenset({node})
        try:
            yield ModelBorrower(self, node)
        except BaseException as error:
            _clear_exception_frames(error)
            if continue_on_error and self.healthy and is_clip_failure(error):
                self.discard((node,))
            else:
                self.close()
            raise
        else:
            self.discard((node,))
        finally:
            self._active = frozenset()

    def discard(self, nodes: Iterator[NodeKey] | tuple[NodeKey, ...]) -> None:
        """Withdraw finished or blocked demand without disturbing other clips."""
        for node in nodes:
            self._remaining.pop(node, None)
            self._keys.pop(node, None)
        for key in tuple(self._owned):
            if not self._has_demand(key):
                try:
                    self._release(key)
                except BaseException:
                    self._load_failed = True
                    raise

    @contextmanager
    def _event(self, action: Literal["load", "unload"], owned: _OwnedModel) -> Iterator[None]:
        spec = owned.spec
        event_hook = model_event if self._model_event is None else self._model_event
        event = event_hook(
            action, spec.kind, weights=spec.weights, device=spec.device, dtype=spec.dtype, instance=owned.instance)
        failure: BaseException | None = None
        try:
            with event:
                try:
                    yield
                except BaseException as error:
                    failure = error
                    raise
        except BaseException as error:
            if failure is not None and error is not failure:
                raise BaseExceptionGroup("Model operation and measurement hook failed", [failure, error]) from None
            raise
        # A recorder may suppress the body exception. It cannot decide whether
        # a model was initialized/released or whether its outputs may publish.
        if failure is not None:
            raise failure

    def _require_alias(self, node: NodeKey, alias: str) -> None:
        if self._closed or node not in self._active or node not in self._remaining:
            raise RuntimeError("Models may be borrowed only during their node")
        if alias not in self._remaining[node]:
            raise ValueError(f"Undeclared inference model: {node}.{alias}")

    def model_identity(self, node: NodeKey, alias: str) -> str:
        self._require_alias(node, alias)
        return str(document_digest(self._key_for(node, alias)))

    def borrow(self, node: NodeKey, alias: str) -> Any:
        try:
            return self._borrow(node, alias)
        except BaseException:
            self._load_failed = True
            raise

    def _borrow(self, node: NodeKey, alias: str) -> Any:
        self._require_alias(node, alias)
        spec = self._remaining[node][alias]
        # Validate the complete bound inventory, including sources removed
        # since planning and assets a backend opens inside its initializer.
        for path in self._expected_assets.get(node, {}):
            self._declared_weight_hash(node, path)
        # Pin content on first demand. Other branches may never borrow their
        # optional models, so do not hash all potential declarations eagerly.
        key = self._key_for(node, alias)
        if spec._key_with(lambda path: self._declared_weight_hash(node, path)) != key:
            raise ValueError(f"Model assets changed during the inference plan: {node}.{alias}")
        if key not in self._owned:
            self._serial += 1
            owned = _OwnedModel(spec, None, f"{id(self)}:{self._serial}")
            try:
                with self._event("load", owned):
                    # Recheck content at the load boundary: small same-size
                    # rewrites can share stat timestamps on coarse filesystems.
                    if spec.key != key:
                        raise ValueError(f"Model assets changed before loading: {node}.{alias}")
                    owned.value = spec.factory()
                    self._owned[key] = owned  # Own partially initialized models too.
                    spec.initialize(owned.value)
                    if spec._key_with(self._weight_hash) != key:
                        raise ValueError(f"Model assets changed while loading: {node}.{alias}")
            except BaseException as error:
                _clear_exception_frames(error)
                if key in self._owned:
                    self._release(key)
                else:
                    self._cleanup(spec.device)
                raise
        return self._owned[key].value

    def _release(self, key: ModelKey) -> None:
        owned = self._owned.pop(key)
        released = False

        def release() -> None:
            nonlocal released
            released = True
            try:
                owned.spec.release(owned.value)
            finally:
                owned.value = None
                self._cleanup(owned.spec.device)

        try:
            with self._event("unload", owned):
                release()
        finally:
            if not released:
                release()  # Recorder failures must not prevent model cleanup.

    def close(self) -> None:
        self._closed = True
        errors: list[BaseException] = []
        for key in tuple(self._owned):
            try:
                self._release(key)
            except BaseException as error:
                _clear_exception_frames(error)
                errors.append(error)
        self._remaining.clear()
        self._keys.clear()
        self._assets.clear()
        self._expected_assets.clear()
        if errors:
            raise BaseExceptionGroup("Inference model cleanup failed", errors)


class InferenceComponent(ABC, Generic[InputT, OutputT]):
    """The direct component API uses the same ownership as a one-node plan."""

    @abstractmethod
    def model_specs(self) -> Mapping[str, ModelSpec[Any]]: ...

    @abstractmethod
    def process_with_models(self, inputs: InputT, models: ModelBorrower) -> OutputT: ...

    def batch_adapter(self) -> BatchAdapter | None:
        return None

    def process(self, inputs: InputT) -> OutputT:
        node = ("standalone", type(self).__name__)
        with InferenceRuntime({node: self.model_specs()}) as runtime, runtime.node(node) as models:
            return self.process_with_models(inputs, models)
