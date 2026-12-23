"""Source-complete inspectable configuration-contract catalog.

Each function reads the whole source tree and imports its configuration modules
on the first call, then returns the same value for the rest of the process.
Importing this module does neither.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import src.utils.configuration.discovery as configuration_discovery
from src.utils.configuration.contracts import (
    ContractDeclarationCollector,
    ContractDeclarations,
    RuntimeBoundaryReference,
    SourceIndex,
    SourceIndexBuilder,
    TypedAdapterContract,
    bind_boundary_authorities,
    inspect_declared_contracts,
)
from src.utils.configuration.sources import iter_source_modules
from src.utils.paths import PROJECT_ROOT

_SOURCE_ROOT = (PROJECT_ROOT / "src").resolve()
_CANONICAL_SYNTHETIC_MODULES = frozenset(
    {
        "src.synthetic_data_generation.scripts.compact_court_storage",
        "src.synthetic_data_generation.scripts.court_scene_assets",
        "src.synthetic_data_generation.scripts.generate_court_scale",
        "src.synthetic_data_generation.scripts.edit_alignment",
        "src.synthetic_data_generation.scripts.review_court_dataset",
        "src.synthetic_data_generation.scripts.run_appearance_variant",
        "src.synthetic_data_generation.scripts.run_scene_pipeline",
        "src.synthetic_data_generation.scripts.generate_publication_visualizations",
        "src.synthetic_data_generation.scripts.visualize_dataset",
        "src.synthetic_data_generation.scripts.visualize_scene_reveal",
    }
)


@dataclass(frozen=True, slots=True)
class RuntimeBoundaryContract:
    """Inspectable field and semantic authorities for one execution boundary."""

    boundary_id: str
    validator_callable: str
    authority_symbols: tuple[str, ...]
    field_paths: tuple[str, ...]
    semantic_constraint_authorities: tuple[str, ...]
    path_role_authorities: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _SourceScan:
    """Everything the catalog extracts from one pass over the source."""

    declarations: ContractDeclarations
    boundaries: tuple[configuration_discovery.DiscoveredRuntimeBoundary, ...]
    index: SourceIndex


@cache
def _source_scan() -> _SourceScan:
    declarations = ContractDeclarationCollector()
    boundaries = configuration_discovery.RuntimeBoundaryCollector()
    index = SourceIndexBuilder()
    for source in iter_source_modules(_SOURCE_ROOT):
        declarations.add(source)
        boundaries.add(source)
        index.add(source)
    return _SourceScan(
        declarations.declarations(), boundaries.boundaries(), index.index()
    )


def source_contract_declarations() -> ContractDeclarations:
    """Return every adapter and schema declared in source."""
    return _source_scan().declarations


@cache
def adapter_contracts() -> tuple[TypedAdapterContract, ...]:
    """Return the inspected contract of every declared adapter and schema."""
    return inspect_declared_contracts(_SOURCE_ROOT, source_contract_declarations())


@cache
def boundary_contracts() -> tuple[RuntimeBoundaryContract, ...]:
    """Return the authorities bound to every published runtime boundary."""
    discovered = tuple(
        boundary
        for boundary in _source_scan().boundaries
        if not boundary.module.startswith("src.synthetic_data_generation.")
        or boundary.module in _CANONICAL_SYNTHETIC_MODULES
    )
    references = tuple(
        RuntimeBoundaryReference(
            boundary_id=f"{boundary.module}:{boundary.callable_name}",
            module=boundary.module,
            callable_name=boundary.callable_name,
            validator_key=boundary.validator_key,
            validator_callable=boundary.validator_callable,
            delegated_boundaries=boundary.delegated_boundaries,
        )
        for boundary in discovered
    )
    bindings = bind_boundary_authorities(
        _source_scan().index, references, adapter_contracts()
    )
    contracts_by_symbol = {
        contract.adapter_symbol: contract for contract in adapter_contracts()
    }
    contracts: list[RuntimeBoundaryContract] = []
    for boundary in discovered:
        boundary_id = f"{boundary.module}:{boundary.callable_name}"
        binding = bindings[boundary_id]
        authorities = tuple(
            contracts_by_symbol[symbol] for symbol in binding.authority_symbols
        )
        validator = boundary.validator_callable or (
            f"{boundary.module}.{boundary.callable_name}"
        )
        semantic_authorities = tuple(
            dict.fromkeys(
                (
                    validator,
                    *binding.semantic_authorities,
                    *(
                        constraint
                        for authority in authorities
                        for constraint in authority.semantic_constraints
                    ),
                )
            )
        )
        contracts.append(
            RuntimeBoundaryContract(
                boundary_id=boundary_id,
                validator_callable=validator,
                authority_symbols=binding.authority_symbols or (validator,),
                field_paths=tuple(
                    f"{authority.adapter_symbol}:{field.path}"
                    for authority in authorities
                    for field in authority.fields
                ),
                semantic_constraint_authorities=semantic_authorities,
                path_role_authorities=tuple(
                    dict.fromkeys(
                        (
                            *binding.path_role_authorities,
                            *(
                                f"{authority.adapter_symbol}:{field.path}:{constraint}"
                                for authority in authorities
                                for field in authority.fields
                                for constraint in field.value_constraints
                                if constraint.startswith("path-role:")
                            ),
                        )
                    )
                ),
            )
        )
    return tuple(contracts)


__all__ = [
    "RuntimeBoundaryContract",
    "adapter_contracts",
    "boundary_contracts",
    "source_contract_declarations",
]
