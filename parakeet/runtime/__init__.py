"""Parakeet runtime coordination package."""

from __future__ import annotations

from .engine import (
  CUBLASLT_WORKSPACE_BYTES,
  DEFAULT_HBM_BW_BPS,
  DEFAULT_MIN_OVERLAP_BYTES,
  DEFAULT_PCIE_BW_BPS,
  DEFAULT_PEAK_FLOPS,
  LIVE_VRAM_SAFETY_RATIO,
  OVERLAP_BENEFIT_MIN_RATIO,
  ExecutionEngine,
  ExecutionMode,
  ExecutionPlan,
  PressureStep,
  VendorWorkspaceEstimate,
  build_shape_env,
  get_execution_engine,
)

__all__ = [
  "CUBLASLT_WORKSPACE_BYTES",
  "DEFAULT_HBM_BW_BPS",
  "DEFAULT_MIN_OVERLAP_BYTES",
  "DEFAULT_PCIE_BW_BPS",
  "DEFAULT_PEAK_FLOPS",
  "LIVE_VRAM_SAFETY_RATIO",
  "OVERLAP_BENEFIT_MIN_RATIO",
  "ExecutionEngine",
  "ExecutionMode",
  "ExecutionPlan",
  "PressureStep",
  "VendorWorkspaceEstimate",
  "build_shape_env",
  "get_execution_engine",
]
