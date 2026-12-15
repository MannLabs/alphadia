# alphadia-search-rs

High-performance alphaDIA backend.

## Notes for users
This repository contains the high-performance backend for alphaDIA. This
code should to used as part of [alphaDIA](https://github.com/MannLabs/alphadia).

### Controlling Thread Count

Control the number of threads used for parallel operations:

**Option 1: Direct call (must be first call after import)**
```python
import alphadia_search_rs
alphadia_search_rs.set_num_threads(4)
```

**Option 2: Environment variable (recommended)**
> ℹ️ **Note:** The environment variable `RAYON_NUM_THREADS` must be set *before* starting Python, or at least before importing `alphadia_search_rs`. Setting it at runtime will not affect the thread pool.

```bash
export RAYON_NUM_THREADS=4
python your_script.py
```

## Development Setup

---

**📌 Versioning Policy**

This repository strictly follows [**Semantic Versioning 2.0.0**](https://semver.org/). Given a version number `MAJOR.MINOR.PATCH`:
- **MAJOR** version for incompatible API changes
- **MINOR** version for backwards-compatible functionality additions
- **PATCH** version for backwards-compatible bug fixes

---

### Prerequisites

- **Rust 1.89.0**
- **Python 3.11+**

### Quick Start

1. **Clone and enter the repository:**
   ```bash
   git clone <repository-url>
   cd alphadia-search-rs
   ```

2. **Set up pre-commit hooks (recommended):**
   ```bash
   # Install pre-commit
   pip install pre-commit
   # or: conda install -c conda-forge pre-commit
   # or: brew install pre-commit

   # Install the git hook scripts
   pre-commit install
   ```

3. **Install Python dependencies:**
   ```bash
   conda activate alphadia-search-rs  # or create environment if it doesn't exist
   pip install maturin
   ```

4. **Build the Rust extension:**
   ```bash
   maturin develop --release
   ```
Omit the `--release` extension for a developer build.

5. **Run tests:**
   ```bash
   cargo test --workspace        # Rust tests
   ```

## Repository Layout

The repository is a Cargo workspace with two crates:

| Crate | Path | Content |
|---|---|---|
| `alphadia-search-rs` | `.` (root) | The search and its Python bindings. It builds the `alphadia_search_rs` wheel. |
| `alphabase-core` | `crates/alphabase-core` | Rust versions of the alphabase functions that the search uses: reading alphabase HDF files, the decoys, the precursor and fragment m/z, and the flattening of a base library. No pyo3 and no numpy. |

`alphabase-core` follows the module paths of alphabase: `alphabase/io/hdf.py` is in `io::hdf`.
Each function names the alphabase function that it copies. alphabase stays the reference: chemistry
data such as amino acid masses comes from the caller and is not stored in Rust. The wheel contains
both crates, so the Python package does not change.

## Testing

`cargo test --workspace` runs the unit tests of both crates. The numerical tests use the smallest data that still
checks the result: a few thousand rows, low noise and a few random draws. They must stay fast in
a debug build.

Tests at realistic data sizes are benchmarks. Mark them with `#[ignore = "benchmark"]` and give
their names the prefix `bench_`. Run them in a release build:

```bash
cargo test --release -- --ignored bench_ --nocapture
```

Tests that compare the SIMD backends pass each backend explicitly (`simd::available_backends()`).
They do not change the process-wide backend with `simd::set_backend`, so they need no
`#[serial]` and run in parallel with the other tests.

## CLI Benchmarking

### Score Benchmark Tool

The `score-benchmark` CLI tool benchmarks multiple implementations of `axis_log_dot_product` to compare performance and verify numerical accuracy.

```bash
# Run the benchmark
cargo run --bin score-benchmark
```

### Troubleshooting

**Library Loading Error on macOS:**
If you encounter the error `dyld[xxxxx]: Library not loaded: @rpath/libpython3.11.dylib` when running `cargo test`, set the library path:

Mac:
```bash
export DYLD_LIBRARY_PATH=$(realpath $(which python)/../../lib)
cargo test
```

Linux:
```bash
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
cargo test
```

## Development Workflow

### Code Quality Standards

This project enforces strict code quality standards via automated tooling:

- **Formatting**: All code must be formatted with `rustfmt`
- **Linting**: All code must pass `clippy` with no warnings
- **Consistency**: Same toolchain used locally and in CI (Rust 1.89.0)

### Pre-Commit Hooks

We use the [pre-commit](https://pre-commit.com/) framework for automated code quality checks:

```bash
# Install pre-commit (one-time setup)
pip install pre-commit

# Install hooks (one-time setup)
pre-commit install
```

### Manual Code Quality Checks

You can run the same checks manually:

```bash
# Format code
cargo fmt

# Check formatting (without modifying files)
cargo fmt --all -- --check

# Run linting
cargo clippy --workspace -- -D warnings

# Run all pre-commit hooks manually
pre-commit run --all-files
```
