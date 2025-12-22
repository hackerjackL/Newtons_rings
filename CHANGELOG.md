# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## Current Release - 2025-12-19

### Added
- Domain-based splits with independent train/val/test per domain
- Publication-grade configs (`configs/vis512_v4_publication_grade.yaml` and mini) for RAW+SRGB paired tracks
- Six core domains: iid, wavelength_shift, bandwidth_extreme, spectral_shape, difficulty, system_variation

### Changed
- Domain-based directory structure (`{domain}/{split}/`)
- Backward-compatible structure (named_splits auto-conversion preserved internally)
