# QOSys — Hybrid Classical-Quantum Microkernel, Formal Execution Contract & Hardware-Anchored Evaluation (`v0.1-eval`)

[![QOSys Eval CI](https://github.com/Thien-y1502/qosys/actions/workflows/ci.yml/badge.svg)](https://github.com/Thien-y1502/qosys/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-no__std%20Microkernel-DEA584.svg)](kernel/src/)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](pyproject.toml)

**QOSys** is an open-source (**Apache-2.0**) capability-enforced hybrid classical-quantum operating system microkernel and Zero-Trust Quantum Hardware Abstraction Layer (**QHAL**) designed to bind hardware privilege isolation, support-scoped generation capabilities, and physical quantum execution contracts end to end.

![QOSys Architecture](docs/assets/qosys_architecture.png)

> **Current Repository Stage (`v0.1-eval` — Microkernel + Full Reproducible Evaluation Artifact):**
> This release publishes the complete **freestanding Rust `no_std` blocking-IPC microkernel**, **9 isolated CPL3 userland crates**, **formal 7-tuple contract & Lemma 4 verification**, **parametric `qosys.exec.v1` + OpenQASM 3 verbatim emitter + Ed25519 receipt gate**, **13 frozen hardware-anchored evaluation CSV/JSON datasets**, **5,100 real physical QPU shots (`Rigetti Cepheus-1-108Q` & `IonQ Forte Enterprise 1`)**, and the **deterministic 4-figure vector generator** so journal reviewers and researchers can reproduce every reported table, statistical test, and figure directly from GitHub.
>
> The user-facing open-source OS ecosystem on top of this verified kernel — Qubit-Ready OS Runtime (`QOSClient` SDK, `HybridOSRouter`, REST/CLI, Interactive Web/CLI Console, and standard OpenQASM 3 import/export), multi-vendor **`qosys-driver-kit`** with automated `SDK_DIRECT` conformance (completing the 5 queued IQM Emerald + Rigetti/IonQ/IBM runs on **Zenodo DOI**), **`QOS Studio`** (`pip install qosys-studio`) shipping **5 deployable/interactive applications** + `create-qos-app`, and bilingual EN/VI tutorials + university workshop — is scheduled for phased Apache-2.0 delivery over our **14-week open-source roadmap** below.

## Verified Evidence Included & Reproducible in `v0.1-eval`

1. **Freestanding x86-64 Rust `no_std` Microkernel & Blocking IPC (`kernel/src/`, `userland/`, `evidence/g7/`):**
   - Compiles from scratch in CI (`cargo build --release --target x86_64-unknown-none`) and passes **26/26 CPL3 unit tests** across 9 isolated crates.
   - Replacing spin-polling with kernel wait-queue blocking `SYS_IPC_RECV` delivers a **148.11x** mean speedup on warm service RPCs (`74.97 -> 0.506 ms`), **149.5 us** median one-way wake latency, and **503x–2,454x** driver syscall reduction (100 MHz ACPI HPET).
2. **Hardware-Anchored 54-Qubit & 108-Qubit Multi-Tenant Evaluation (`src/qosys_eval/`, `experiments/`):**
   - 40 paired episodes per regime anchored on live **IQM Emerald 54Q** and **Rigetti Cepheus-1-108Q** calibration snapshots (`evidence/g9b/calibrations/`), comparing QOSys against 8 baselines (including fair one-line TTL challengers `B5_plus_ttl` / `B6_plus_ttl`): recovers **+15.38 pp** drift fidelity on Cepheus while honestly reporting drift parity with TTL challengers, revealing a 54q (`Util=0.50`) → 108q (`Util=1.00`) buffer-capacity phase transition, and achieving **1.00** unauthorized blocking with **0** contract violations.
3. **Real Circuit-Level QEC Deadlines (`Stim 1.16 + PyMatching 2.4`) & 3-Condition Distributed Purification:**
   - Real rotated surface codes (`d = 3, 5, 7`, measured host CPU decode `4.50–38.05 us`) validating fail-closed deadline quarantine while honestly bounding above-threshold physical noise ($p = 0.015 > p_{\mathrm{th}}$).
   - Non-confounded 3-condition distributed evaluation separates clean-link algorithmic parity (`0.7559 == 0.7559`) from a **+0.2745** pure OS gain and **100%** Lemma 4 cross-node blocking under contention.
4. **Real Physical QPU Validation (`evidence/g9b/` — 5,100 Physical Shots, `PORTAL_WEB_BRIDGED`):**
   - **Rigetti Cepheus-1-108Q (5,000 shots):** Calibration-aware Bell (`$104,$105`, `0.9340`) vs. naive low-index (`$1,$2`, `0.6480`) → **+28.6 pp** (`p = 1.61e-59`); multi-tenant buffer isolation on identical victim qubits (`$104,$105`, `0.8920` vs. adjacent `0.8140`) → **+7.8 pp** (`p = 1.03e-6`, Tenant B control `p = 0.492` non-significant).
   - **IonQ Forte Enterprise 1 (100 shots):** Portable 4-qubit GHZ (`0.9700`) vs. Rigetti (`0.7760`) → **+19.4 pp** (`p = 1.95e-7`) without application rewrite.
   - **Transparent Queue Boundary:** Five submitted **IQM Emerald 54Q** jobs remain transparently logged as `QUEUED_PENDING_WINDOW` (zero simulated/extrapolated counts), and physical FPGA open-controller HIL remains explicitly bounded as Tier-2 hardware.

## Quick CPU Start (scikit-learn / NumPy / SciPy — No PyTorch Required)

To verify all frozen QEMU IPC benchmarks, 4,160 hardware-anchored multi-tenant/drift episodes, 5,100 physical QPU shots, paired bootstrap 95% CIs, and `scikit-learn` standardized Ridge episode diagnostics in seconds on any standard CPU machine (without installing PyTorch, QEMU, or a Rust toolchain):

```bash
pip install -r requirements_cpu.txt
python run_sklearn_repro.py
```

This writes verified JSON summaries and diagnostic vector/raster plots to `outputs_cpu/` while leaving all Rust `no_std` microkernel sources (`kernel/`, `userland/`) and frozen evidence archives intact.

## Quickstart & 1-Command Artifact Verification

```bash
# 1. Install QOSys Core + Evaluation dependencies (Python 3.12+)
pip install setuptools pytest -r requirements-dev.txt stim pymatching cryptography scipy matplotlib
pip install --no-deps --no-build-isolation -e .

# 2. Run the full Python core, contract, OpenQASM 3, receipt, 54q/108q & Stim+PyMatching test suite
pytest tests/ -q

# 3. Verify real physical QPU statistics (5,100 shots) and regenerate all 4 vector figures
python scripts/analyze_g9b_results.py
python benchmarks/generate_figures.py --from-frozen-apps-csv --out-dir /tmp/qosys_figures

# 4. Run Rust CPL3 userland tests (26/26) & build freestanding no_std x86-64 microkernel
cd userland && cargo test --workspace
rustup target add x86_64-unknown-none
cd ../kernel && cargo build --release --target x86_64-unknown-none
```

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) and [`docs/ARCHITECTURE_LINUX_VS_QOSYS.md`](docs/ARCHITECTURE_LINUX_VS_QOSYS.md) for exact SHA-256 verification and layer-by-layer classical OS comparisons.

## 14-Week Open-Source Ecosystem Roadmap (Apache-2.0)

Building directly on this verified `v0.1-eval` kernel and benchmark substrate, our planned 3.5-month community ecosystem release covers:

| Phase | Timeline | Planned Open-Source Deliverables (Apache-2.0) |
|---|---|---|
| **Milestone 1: Qubit-Ready OS Runtime & Interactive Console (`v0.2-runtime`)** | Weeks 1–5 | Complete open userland runtime (`QOSClient` SDK, `HybridOSRouter`, `qos-studio` CLI, local REST gateway), standard **OpenQASM 3** import/export for existing Qiskit/Cirq circuits, and an **Interactive Web/CLI Console** so users without physical hardware can explore quantum execution and OS fault quarantine locally on `vQPU`. |
| **Milestone 2: Multi-Vendor Real-QPU Driver Kit & Zenodo Dataset (`v0.5-drivers`)** | Weeks 6–10 | `qosys-driver-kit` (`qosys.qhal.v1`) template & `qos-studio conformance` harness wrapping heterogeneous cloud QPUs (Open Quantum / Rigetti / IQM / IonQ / IBM Quantum Open) behind Zero-Trust `VerifyReport` and automated `SDK_DIRECT` Ed25519 receipts, completing the 5 queued IQM Emerald + multi-vendor validation runs archived on **Zenodo DOI**. |
| **Milestone 3: 5 Deployable Quantum Apps, PyPI & Open Education (`v1.0.0`)** | Weeks 11–14 | Public PyPI release (`pip install qosys-studio`) shipping **5 deployable Zero-Bypass applications** (`QAOA MaxCut`, `VQE H2`, `Hybrid QML`, `Qubit & Entanglement Explorer`, `Live QPU Health & Crosstalk Monitor`), a `create-qos-app` starter template, 4 bilingual English/Vietnamese first-principles tutorials, and 1 open hands-on university workshop. |

## Contributing, Security & License

- Contributions welcome via pull requests — see [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`SECURITY.md`](SECURITY.md).
- Released under the **Apache License 2.0** — see [`LICENSE`](LICENSE).
