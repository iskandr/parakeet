"""Thin entry-point delegating pairwise fold tiling to :mod:`parakeet.transforms.monoid_tile`.

Pairwise query-vs-reference associative fold tiling (rectangular CPU register
tiles and GPU shared-memory row folds) is unified with streaming monoid tiling
in :mod:`parakeet.transforms.monoid_tile`, using general IR associativity proofs
via :func:`parakeet.transforms.algebraic_properties.is_associative_fold`.
"""

from .monoid_tile import COLUMNS, ROWS, tile_pairwise_folds

__all__ = ["COLUMNS", "ROWS", "tile_pairwise_folds"]
