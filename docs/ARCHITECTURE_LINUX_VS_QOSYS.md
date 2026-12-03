# Architectural Comparison: Classical Operating Systems (Linux / Windows) vs. QOSys (Core & 14-Week Roadmap)

`QOSys` does not attempt to duplicate a monolithic classical desktop operating system. Instead, it establishes a **minimal capability-enforced hybrid classical-quantum microkernel and Zero-Trust QHAL substrate** (in the architectural tradition of `seL4`, `EROS`, and `QNodeOS`) designed specifically for quantum physical invariants that classical kernels do not model.

## Layer-by-Layer Architectural Mapping

| Layer | Classical OS (Linux / Windows) | QOSys Core (`v0.1-eval` Available Today) | Planned 14-Week Open-Source Ecosystem (`Apache-2.0`) |
|---|---|---|---|
| **1. Applications** | Desktop / Server / IDE Apps | Isolated CPL3 test clients (`qapp_primary`, `qapp_secondary`) and `qosys` reference CLI | `QOS Studio` (`pip install qosys-studio`), Interactive Web/CLI Console, `create-qos-app` template, and **5 deployable apps** (`QAOA MaxCut`, `VQE H2`, `Hybrid QML`, `Qubit & Entanglement Explorer`, `Live QPU Health & Crosstalk Monitor`) |
| **2. Runtime / SDK / IR** | `glibc` / POSIX / Win32 | Frozen JSON execution contracts (`qosys.exec.v0`, `qosys.exec.v1`), standard **OpenQASM 3.0** verbatim lowering, and deterministic statevector/noise parsers | `QOSClient` Python SDK, `HybridOSRouter`, REST/CLI gateway, and standard OpenQASM 3 circuit import/export for Qiskit/Cirq interoperability |
| **3. System Policy Broker** | `systemd` / D-Bus / Windows SCM | CPL3 Trust Anchor (`qexecd`), formal 7-tuple contract (`qosys_formal`, Lemma 4 `AuthSupp`), Ed25519 receipt gate, 54q/108q calibration-drift & `Stim + PyMatching` QEC deadline evaluation | Live calibration-freshness leases and interactive quarantine dashboard across local `vQPU` and multi-vendor cloud QPUs |
| **4. System Call ABI** | POSIX `syscall` / `ntdll` | Frozen minimal syscall ABI (`qosys.sys.v0`: `SYS_IPC_SEND`, wait-queue blocking `SYS_IPC_RECV`, `SYS_CLOCK_READ`, `SYS_ABI_INFO`, `SYS_LOG_WRITE`, handle transfer) | Extended handle attestation and cross-vendor telemetry hooks |
| **5. Kernel Core (Ring 0)** | Linux CFS / NT Kernel, Page Tables, SMP | Freestanding Rust `no_std` x86-64 UEFI microkernel (`kernel/src/`): 7 isolated `CR3` roots, wait-queue blocking IPC, 100 MHz ACPI HPET clock, monotonic `(generation << 32 | slot)` capabilities, SHA-256 boot-graph | Hardened x86-64 microkernel telemetry and zero-copy shared-ring benchmarks |
| **6. Clock Domains** | Unified host monotonic clock | Explicit clock-domain tagging (`HOST_MONOTONIC`) preventing silent cross-clock deadline bugs | Multi-domain separation across `HOST_MONOTONIC`, `CONTROLLER_MONOTONIC`, and `REMOTE_PROVIDER_TIME` |
| **7. HAL / Driver Model** | Trusted Ring-0 kernel modules | **Untrusted CPL3 QHAL (`qosys.qhal.v0` / `qosys.qhal.noise.v1`)**: `qdriver_ideal`, `qdriver_alternate`, `LocalNoiseQDriver` (zero-rewrite driver substitution; drivers cannot forge `physical_qpu_executed=true`) | `qosys-driver-kit` conformance suite, cryptographic receipts (`Ed25519` / `pot.job.v1`), and multi-vendor cloud QPU & open-controller drivers |
| **8. Hardware & Execution** | x86-64 CPU / PCIe / DMA | Deterministic `vQPU` & depolarizing Pauli trajectory reference backends (strictly separated from physical-hardware evidence) | Cross-vendor physical QPU hardware validation and open Zenodo DOI benchmark dataset |

## Why Classical Kernel Abstractions Break on Quantum Hardware

1. **Entanglement Does Not Imply Ownership (Lemma 4):** Two qubits owned by separate tenants can become physically entangled ($E$) without granting transitive operational or measurement authority ($R$). `src/qosys_formal/lifecycle.py` models $E$ and $R$ separately and enforces support-scoped authority (`AuthSupp`).
2. **Untrusted Quantum Drivers:** Cloud/FPGA drivers are large, network-facing, and hardware-specific. Placing them in isolated CPL3 address spaces prevents driver bugs or forged metadata from corrupting the kernel or promoting simulation outputs to `PHYSICAL_QPU`.
3. **Time-Varying Hardware Validity:** Unlike classical CPU cores whose instruction semantics remain static across boots, superconducting and trapped-ion gates drift over time. The execution contract binds every dispatch to explicit capability generations and calibration digests so stale capabilities fail closed.
