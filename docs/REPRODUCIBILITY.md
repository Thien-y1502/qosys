# Reproducibility Guide — QOSys (`v0.1-eval`, Apache-2.0)

This guide enables independent peer reviewers and researchers to verify every formal theorem, kernel build, hardware-anchored simulation table, `Stim + PyMatching` QEC deadline result, 3-condition distributed purification result, 5,100-shot physical QPU analysis, and publication figure directly from this repository.

## 1. Automated Verification Matrix

| Verification Target | Command | Expected Outcome |
|---|---|---|
| Python Core, Formal Contract, OpenQASM 3, Ed25519 Receipts, 54q/108q & Stim+PyMatching Tests | `pytest tests/ -q` | 100% PASS across 14 test modules |
| Rust CPL3 Userland Crates (9 crates) | `cd userland && cargo test --workspace` | `26/26` tests PASS |
| Freestanding Rust `no_std` x86-64 Microkernel | `rustup target add x86_64-unknown-none && cd kernel && cargo build --release --target x86_64-unknown-none` | Clean release ELF build |
| Physical QPU Statistical Analysis (5,100 shots) | `python scripts/analyze_g9b_results.py` | Recomputes exact Wilson CIs, Fisher exact p-values, Hellinger fidelities, and TVD |
| Deterministic 4-Figure Vector Generation | `python benchmarks/generate_figures.py --from-frozen-apps-csv --out-dir /tmp/qosys_figs` | Emits `fig1..fig4.{pdf,svg,png}` + provenance JSONs |
| Frozen Dataset SHA-256 Audit | `python -c "import hashlib, json, pathlib; p=json.loads(pathlib.Path('experiments/provenance_sha256.json').read_text()); arts=p['artifacts']; assert all(hashlib.sha256((pathlib.Path('experiments')/k).read_bytes()).hexdigest()==v['sha256'] for k,v in arts.items()); print('ALL SHA-256 MATCH:', len(arts))"` | `ALL SHA-256 MATCH: 13` across all frozen CSV/JSON files |

## 2. Evidence-Class Separation & Scope Boundaries

- **Native Microkernel Emulation (`evidence/g7/`):** 1-vCPU QEMU q35/TCG with 100 MHz ACPI HPET measurements (`148.11x` warm blocking-IPC speedup, `149.5 us` median one-way wake). Not bare-metal SMP silicon.
- **Hardware-Anchored Multi-Tenant Simulation (`experiments/`):** Anchored on live 54-qubit IQM Emerald and 108-qubit Rigetti Cepheus-1-108Q calibration snapshots (`evidence/g9b/calibrations/`).
- **Circuit-Level Stabilizer Decoding (`experiments/axis3_g12_qec_deadlines.csv`):** Executed with real `Stim` + `PyMatching` rotated surface codes (`d = 3, 5, 7`) and measured host CPU decode times.
- **Physical QPU Execution (`evidence/g9b/`):** 6 completed jobs (5,100 shots across Rigetti Cepheus-1-108Q and IonQ Forte Enterprise 1) via `PORTAL_WEB_BRIDGED` transport; 5 submitted IQM Emerald 54Q jobs are transparently logged as `QUEUED_PENDING_WINDOW` with zero extrapolated counts.
- **Phased Open-Source Boundary (`QOS Studio`):** Figure 4(c) plots frozen deterministic Zero-Bypass outputs from `benchmarks/fig4_apps_plot_data.csv`; the `QOS Studio` developer SDK, REST gateway, and reference apps are provided in the peer-review submission bundle and scheduled for phased public open-source release under our 14-week roadmap.
