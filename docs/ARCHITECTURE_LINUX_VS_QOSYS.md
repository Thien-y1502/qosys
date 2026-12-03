# Architectural Comparison: Classical Operating Systems (Linux / Windows) vs. QOSys (`v0.1-seed` & 14-Week Roadmap)

`QOSys` does not attempt to duplicate a monolithic classical desktop operating system. Instead, it establishes a **minimal capability-enforced hybrid classical-quantum microkernel and Zero-Trust QHAL substrate** (in the architectural tradition of `seL4`, `EROS`, and `QNodeOS`) designed specifically for quantum physical invariants that classical kernels do not model.

## Layer-by-Layer Architectural Mapping

| Layer | Classical OS (Linux / Windows) | QOSys `v0.1-seed` (Available Today) | Planned 14-Week Open-Source Ecosystem (`Apache-2.0`) |
|---|---|---|---|
| **1. Applications** | Desktop / Server / IDE Apps | Isolated CPL3 test clients (`qapp_primary`, `qapp_secondary`) and `qosys` reference CLI | `QOS Studio` Python SDK/CLI (`pip install qosys-studio`), REST console, and open reference apps (`QAOA MaxCut`, `Hybrid QML`, `VQE H2`) |
| **2. Runtime / Compiler / IR** | `glibc` / POSIX / Win32 | Frozen JSON execution contracts (`qosys.exec.v0`, `qosys.exec.noise.v1`) and deterministic statevector/noise parsers | Parametric `qosys.exec.v1`, open `qosys-dsl` frontend, bidirectional **OpenQASM 3.0** emitter, and **Unitary Compiler Collection (UCC)** pass plugin |
| **3. System Policy Broker** | `systemd` / D-Bus / Windows SCM | CPL3 Trust Anchor (`qexecd`) + formal 7-tuple execution contract (`qosys_formal`) enforcing Lemma 4 (`AuthSupp`) and `NoiseTrustPolicy` | Calibration-freshness leases (`Fresh`), 1-hop multi-tenant crosstalk isolation, and `Stim + PyMatching` QEC cycle-deadline enforcement |
| **4. System Call ABI** | POSIX `syscall` / `ntdll` | Frozen minimal syscall ABI (`qosys.sys.v0`: `SYS_IPC_SEND`, wait-queue blocking `SYS_IPC_RECV`, `SYS_CLOCK_READ`, `SYS_ABI_INFO`, `SYS_LOG_WRITE`, handle transfer) | Extended handle attestation and cross-vendor telemetry hooks |
| **5. Kernel Core (Ring 0)** | Linux CFS / NT Kernel, Page Tables, SMP | Freestanding Rust `no_std` x86-64 UEFI microkernel (`kernel/src/`): 7 isolated `CR3` roots, wait-queue blocking IPC, 100 MHz ACPI HPET clock, monotonic `(generation << 32 | slot)` capabilities, SHA-256 boot-graph | Hardened x86-64 microkernel telemetry and zero-copy shared-ring benchmarks |
| **6. Clock Domains** | Unified host monotonic clock | Explicit clock-domain tagging (`HOST_MONOTONIC`) preventing silent cross-clock deadline bugs | Multi-domain separation across `HOST_MONOTONIC`, `CONTROLLER_MONOTONIC`, and `REMOTE_PROVIDER_TIME` |
| **7. HAL / Driver Model** | Trusted Ring-0 kernel modules | **Untrusted CPL3 QHAL (`qosys.qhal.v0` / `qosys.qhal.noise.v1`)**: `qdriver_ideal`, `qdriver_alternate`, `LocalNoiseQDriver` (zero-rewrite driver substitution; drivers cannot forge `physical_qpu_executed=true`) | `qosys-driver-kit` conformance suite, cryptographic receipts (`Ed25519` / `pot.job.v1`), and multi-vendor cloud QPU & open-controller drivers |
| **8. Hardware & Execution** | x86-64 CPU / PCIe / DMA | Deterministic `vQPU` & depolarizing Pauli trajectory reference backends (strictly separated from physical-hardware evidence) | Cross-vendor physical QPU hardware validation and open Zenodo DOI benchmark dataset |

## Why Classical Kernel Abstractions Break on Quantum Hardware

1. **Entanglement Does Not Imply Ownership (Lemma 4):** Two qubits owned by separate tenants can become physically entangled ($E$) without granting transitive operational or measurement authority ($R$). `src/qosys_formal/lifecycle.py` models $E$ and $R$ separately and enforces support-scoped authority (`AuthSupp`).
2. **Untrusted Quantum Drivers:** Cloud/FPGA drivers are large, network-facing, and hardware-specific. Placing them in isolated CPL3 address spaces prevents driver bugs or forged metadata from corrupting the kernel or promoting simulation outputs to `PHYSICAL_QPU`.
3. **Time-Varying Hardware Validity:** Unlike classical CPU cores whose instruction semantics remain static across boots, superconducting and trapped-ion gates drift over time. The execution contract binds every dispatch to explicit capability generations and calibration digests so stale capabilities fail closed.
