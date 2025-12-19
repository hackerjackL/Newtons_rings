# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [2.1.0] - 2025-12-19

### Added
- **Taxonomy-tree splits**: New `configs/vis512_v3_taxonomy_tree_benchmark.yaml`, splitting OOD-Light's type/bandwidth/shape into more "pure" sub-splits, reducing interpretation disputes.
- **Cross-Track matrix**: `tools/make_protocol_view.py` preset mapping upgraded to taxonomy-tree friendly (train/val training side, other splits test side); new `tools/make_cross_track_matrix.py` to generate raw2srgb + srgb2raw bidirectional views in one command.
- **Release pipeline**: New `tools/release_benchmark.py`, one-command pipeline for dataset→views→checksums→physics_verify→physics_report.
- **Repro tooling**: `tools/checksum.py` defaults to cover v3 directories (images_raw/images_srgb/images_fft/sequences_*/views); physics verification output defaults to `verify_physics/`, report scripts compatible with old and new paths.
- **Measurability stratification**: New `fringe_gt.measurability` (based on visibility×coherence) and evaluation output `by_measurability_bin` stratification.

### Changed
- Improved taxonomy-tree split organization for clearer OOD evaluation
- Enhanced cross-track protocol support for better domain shift analysis

---

## [2.0.0] - 2025-12-19

### Major Refactoring
- **Modular architecture**: Split large files (>500 lines) into clear modules following Single Responsibility Principle
- **New module structure**:
  - `core/`: Core simulator modules (simulator_base, spectral)
  - `rendering/`: Rendering pipeline (params_builder, constraints, single_sample, sequence)
  - `camera/`: Camera subsystem aggregation
  - `optics/`: Optics subsystem aggregation
- **100% backward compatibility**: All old import paths remain functional
- **Fixed `__version__` export issue**

### Improved
- Code maintainability and testability
- Module responsibility clarity
- Reduced largest file from 549 lines to ~220 lines per file
- Reduced largest function from 250 lines to ~120 lines

### Documentation
- Added comprehensive architecture documentation
- Added refactoring summary
- Improved code organization documentation

---

## [1.2.0] - Previous

### Added
- RGB camera support with dual-track output
- OOD configurations for light and camera domains
- Physics consistency verification scripts

### Changed
- Enhanced configuration system
- Improved label building with domain metadata

---

## [1.1.0] - Previous

### Added
- RGB camera observation track
- Multiple camera profile support
- ISP processing pipeline

---

## [1.0.0] - Initial Release

### Added
- Basic Newton's Rings simulation
- Grayscale intensity observation
- JSONL label format
- YAML configuration system
- Dataset generation pipeline
- Physics verification tools

---

**Note**: For detailed architecture changes, see [ARCHITECTURE.md](ARCHITECTURE.md).  
For benchmark protocol changes, see [benchmark/BENCHMARK.md](benchmark/BENCHMARK.md).
