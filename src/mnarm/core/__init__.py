"""Core utilities for deterministic execution, atomic I/O, and provenance locks."""

from mnarm.core.determinism import _git_metadata, build_run_lock, compute_code_tree_sha256, compute_run_fingerprint, current_hardware_signature, make_generator, seed_everything
from mnarm.core.io import load_yaml, sha256_bytes, sha256_file, write_json_atomic

__all__ = [
    "_git_metadata",
    "build_run_lock",
    "compute_code_tree_sha256",
    "compute_run_fingerprint",
    "current_hardware_signature",
    "load_yaml",
    "make_generator",
    "seed_everything",
    "sha256_bytes",
    "sha256_file",
    "write_json_atomic",
]
