# QOSys — Hybrid Classical-Quantum Microkernel & Execution Contract (`v0.1-seed`)

[![QOSys Core CI](https://github.com/Thien-y1502/qosys/actions/workflows/ci.yml/badge.svg)](https://github.com/Thien-y1502/qosys/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-no__std%20Microkernel-DEA584.svg)](kernel/src/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)

**QOSys** is an open-source (**Apache-2.0**) hybrid classical-quantum operating system microkernel and execution-contract substrate built around **hardware privilege isolation**, **support-scoped generation capabilities**, and a **Zero-Trust Quantum Hardware Abstraction Layer (QHAL)**.

> **Current Repository Stage (`v0.1-seed`):** This initial public release publishes the verified **microkernel & execution-contract foundation** (freestanding x86-64 Rust `no_std` blocking-IPC kernel, isolated CPL3 userland services, formal 7-tuple contract model, frozen ABI schemas, and deterministic reference `vQPU`). The full developer ecosystem — open compiler/DSL & OpenQASM 3 / UCC bridge, multi-vendor QHAL Driver Kit, `QOS Studio` SDK/CLI/apps, and public hardware benchmarks — is scheduled for open phased delivery over our **3.5-month (14-week) roadmap** below.

## Core Design Principles

1. **Minimal Trusted Computing Base (Ring 0 + CPL3 Trust Anchor):** User-mode quantum device drivers (`qdriver.*`) run strictly outside the kernel in isolated `CR3` address spaces and cannot forge execution reports or bypass executive policy checks (`qexecd`).
2. **Wait-Queue Blocking IPC & Monotonic Capabilities:** Freestanding x86-64 UEFI Rust `no_std` kernel (`kernel/src/`) implementing wait-queue blocking `SYS_IPC_RECV`, 100 MHz ACPI HPET monotonic timing (`SYS_CLOCK_READ`), SHA-256 boot-graph admission, and monotonic `(generation << 32 | slot)` handle tokens.
3. **Support-Scoped Authority Under Entanglement (Lemma 4):** Formal state machine [`src/qosys_formal/lifecycle.py`](src/qosys_formal/lifecycle.py) separates physical/distributed entanglement correlations ($E$) from operational resource ownership ($R$) so entanglement never grants transitive authority.
4. **Zero-Rewrite Driver Substitution:** Swapping user-mode QPU driver ELFs (`qdriver_ideal` vs. `qdriver_alternate`) requires zero changes to kernel, executive, or application binaries.

## What Is Included in `v0.1-seed` Today

- [`kernel/src/`](kernel/src/) — Freestanding Rust `no_std` x86-64 UEFI microkernel (7 isolated `CR3` page-table roots, blocking IPC wait-queues, ACPI HPET clock, capability handles, zero-copy boot VFS).
- [`userland/`](userland/) — 9 Rust CPL3 crates (`qosys_cpl3_rt`, `qosys_exec_parser`, `qosys_qhal_wire`, `qosys_vqpu`, `qexecd`, `qapp_primary`, `qapp_secondary`, `qdriver_ideal`, `qdriver_alternate`) — **26/26 unit tests passing**.
- [`src/qosys_formal/`](src/qosys_formal/) — Executable formal 7-tuple execution-contract state machine and syscall ABI reference.
- [`src/qosys_vqpu/`](src/qosys_vqpu/) — Deterministic reference virtual QPU, noise service, and CLI (`qosys`).
- [`interfaces/`](interfaces/) — Frozen JSON contract and syscall schemas (`qosys.exec.v0`, `qosys.sys.v0`, `qosys.arch.v0`).
- [`docs/ARCHITECTURE_LINUX_VS_QOSYS.md`](docs/ARCHITECTURE_LINUX_VS_QOSYS.md) — 10-layer comparison between classical operating systems (Linux/Windows) and QOSys.

## 3.5-Month Open-Source Ecosystem Roadmap (14 Weeks — Apache-2.0)

| Phase | Timeline | Planned Open-Source Deliverables |
|---|---|---|
| **Milestone 1: Open Compiler & IR Bridge** | Weeks 1–5 | Parametric contract IR (`qosys.exec.v1`), minimal open contract DSL (`qosys-dsl`), bidirectional **OpenQASM 3.0** (`#pragma braket verbatim` + physical qubits) emitter, and **Unitary Compiler Collection (UCC)** compiler-pass plugin. |
| **Milestone 2: Multi-Vendor QHAL Driver Kit & QPU Benchmarks** | Weeks 6–10 | `qosys-driver-kit` template & conformance suite, cryptographic receipt verification (`Ed25519` / `pot.job.v1`), multi-vendor QPU adapters (Open Quantum / Rigetti / IQM / IonQ / IBM), `Stim + PyMatching` QEC cycle-deadline evaluator, and open Zenodo DOI hardware benchmark dataset. |
| **Milestone 3: `QOS Studio` SDK, Reference Apps & Open Education** | Weeks 11–14 | PyPI package (`pip install qosys-studio`), CLI & REST control console, open reference apps (`QAOA MaxCut`, `Hybrid QML`, `VQE H2`), bilingual English/Vietnamese first-principles tutorials, and an open university workshop. |

## Quickstart (`v0.1-seed`)

```bash
# 1. Install QOSys Core in editable mode (Python 3.11+)
pip install setuptools jsonschema numpy pytest
pip install --no-deps --no-build-isolation -e .

# 2. Run the Python formal contract & vQPU verification suite (60 tests)
pytest tests/ -q

# 3. Run the Rust CPL3 userland unit test suite (26 tests across 9 crates)
cd userland && cargo test --workspace

# 4. Build the freestanding x86-64 Rust no_std microkernel
rustup target add x86_64-unknown-none
cd ../kernel && cargo build --release --target x86_64-unknown-none
```

## Contributing, Security & License

- Contributions welcome via pull requests — see [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`SECURITY.md`](SECURITY.md).
- Released under the **Apache License 2.0** — see [`LICENSE`](LICENSE).
