# Ojanvu Planck 2 (Room-Temperature Quantum Computer) — Hardware Validation & QOSys Integration Report

![Letter of Appreciation to Ojanvu Quantum Labs](figures/thank_you_ojanvu_planck2.png)

- **Author:** **Bui Phi Hung** — *Young Researcher & Creator of QOSys (Vietnam)*
- **Project Repository:** [https://github.com/Thien-y1502/qosys](https://github.com/Thien-y1502/qosys)
- **Project Website:** [https://albuspotter.vercel.app/](https://albuspotter.vercel.app/)
- **Organization:** [**Ojanvu Quantum Labs**](https://www.ojanvu.com) (`https://www.ojanvu.com`)
- **Hardware Under Test:** **Ojanvu Planck 2 (Room-Temperature Quantum Computer)** (`alpha`, `device_id: qpu_254f9eac3455`, 336Q Optical Architecture, `ap-south-1` Mumbai)
- **Cloud & Public Verification:** [**Ojanvu Quantum Cloud**](https://cloud.ojanvu.com) · [Public Receipt Verification (`cloud.ojanvu.com/verify`)](https://cloud.ojanvu.com/verify)
- **Official Featured Validation Page:** [ojanvu.com/research/validations/bui-phi-hung-qosys-planck2-validation/](https://www.ojanvu.com/research/validations/bui-phi-hung-qosys-planck2-validation/)
- **Audit Scope:** Four live empirical waves (**Wave 1 Baseline Capabilities → Wave 2 Compiler Patch, Optical Solvers & Latency → Wave 2.5 Live API Post-Fix Verification → Wave 3 Full 336-Qubit Capacity Certification**), spanning **186 total campaign jobs** (`44` Wave 1 + `75` Wave 2 + `7` Wave 2.5 + `60` Wave 3) with **179 verified public live provider job IDs** (`41` Wave 1 + `71` Wave 2 + `7` Wave 2.5 + `60` Wave 3) and reproducible CSV tables in [`data/`](data/). Every `provider_job_id` can be publicly verified on [Ojanvu Quantum Cloud Verify](https://cloud.ojanvu.com/verify).

> **Transparency & Reproducibility Note:** Every quantitative result, confidence interval, residual, latency measurement, and `provider_job_id` in this public report comes directly from live executions on **Ojanvu Planck 2 (Room-Temperature Quantum Computer)** via **Ojanvu Quantum Cloud** (`api.ojanvu.com`). All positive wins, hardware operating boundaries, and remaining precision limitations are reported candidly.

---

## 1. Purpose of Testing & QOSys Integration

We integrated **Ojanvu Planck 2 (Room-Temperature Quantum Computer)** via [**Ojanvu Quantum Cloud**](https://cloud.ojanvu.com) as a live remote backend within **QOSys** ([`Thien-y1502/qosys`](https://github.com/Thien-y1502/qosys)) — passing all **12/12 checks** of the public `qosys.qhal.v1` driver conformance suite — to evaluate real-world end-to-end workloads beyond toy single-circuit demos:

1. **Wave 1 Hardware Capability Baseline:** Measuring `2Q–32Q` GHZ entanglement scaling, `4Q` mirror-circuit depth (`2–64` layers), QEC logical survival (`[[4,2,2]]` and Repetition `d = 3, 5, 7`), `4Q` QFT roundtrip, `VQE-H2`, `QAOA` MaxCut, and pre-patch CHSH baseline.
2. **Non-Clifford Entanglement & Compiler Fidelity:** Re-verifying CHSH Bell inequality violations, multi-cut non-Clifford circuit accuracy (`k = 1..6` cuts), and `cx; rz(θ); cx` ZZ-block fusion following Ojanvu Quantum Labs' `HYBRID_CIRCUIT_CUTTING` deployment.
3. **Large-Scale Optical Coherent Solvers:** Benchmarking Planck 2's native optical solvers — **512-variable dense QUBO** (`130,816` couplings), **up to 10,000-variable sparse BQM**, **Ising spin glass**, and the **26×26 Coherent Linear System Solver** — against matched classical baselines (multi-restart CPU Simulated Annealing and NumPy `float64`).
4. **Cross-Region Cloud Latency & Concurrency (Vietnam ↔ Mumbai):** Measuring HTTP/1.1 vs. persistent HTTP/2 keep-alive round-trip time, live QPU end-to-end latency, concurrent variational parameter-shift dispatch, and mixed 4-workload concurrency.
5. **Compact Hybrid Quantum–Classical Inference:** Evaluating a compact 5-parameter hybrid quantum–classical classification benchmark executed live through `HYBRID_CIRCUIT_CUTTING` alongside QUBO-32 feature selection.

---

## 2. Executive Summary Across All Four Waves

| Milestone | Scope & Live Jobs | Key Empirical Findings on Ojanvu Planck 2 | Outcome |
|---|---|---|---|
| **Wave 1 (Baseline Capabilities)** | `44` campaign jobs (`41` public hardware jobs, `8,076` shots) | `2Q–32Q` GHZ scaling (`97.5%–100.0%` support; **`32Q = 99.0%`**, `TVD = 0.015` vs MPS-100Q), **`64`-layer mirror circuit (`100.0%` survival, `TVD = 0.0`)**, **`100.0%` logical survival** across `[[4,2,2]]` & Repetition `d = 3, 5, 7` QEC codes, **`100.0%` 4Q QFT roundtrip**, `qosys.qhal.v1` driver conformance (`12/12` PASS); diagnosed a post-`CX` `q[0]` marginal collapse limiting CHSH to `S = 1.5700 ± 0.0673`. | Baseline established; CHSH root cause reported to Ojanvu Quantum Labs |
| **Wave 2 (Compiler Patch & Optical Solvers)** | `75` campaign jobs (`71` public jobs, `7,614` shots) | Confirmed `HYBRID_CIRCUIT_CUTTING` restored CHSH to **`S = 2.8950 ± 0.0690`** (`+12.97σ > 2.0`), mapped the `k = 5 → 6` cut boundary (`5.24×` TVD step), verified dense QUBO (`N = 512`) & sparse BQM (`N = 200..5,000`) wins over CPU SA, achieved `2.37e-5`–`4.36e-5` residual on `26×26` Poisson PDEs (`12–99 ms`), profiled Vietnam ↔ Mumbai HTTP/2 (`3.19×` RTT speedup), and logged 5 API findings + `POST /v1/jobs/batch` proposal. | Patch verified; 5 API issues & batch proposal shared |
| **Wave 2.5 (Post-Fix Live Audit)** | `7` live jobs (`286` shots) | Directly re-tested all 5 reported API findings on `api.ojanvu.com`: **4 of 5 fixes confirmed live** (`ising` explicit ferromagnetic convention, `ising` symmetric `J` exact parity `diff = 0.0`, `qubo/hybrid` billing reduced `2.0× → 1.0×`, explicit `NATIVE_CLIFFORD_MBQC` & `NATIVE_BLOCH_FALLBACK` execution modes); Ojanvu Quantum Labs refunded `+550` impacted shots and confirmed both `POST /v1/jobs/batch` and `/v1/solve/linear` float64 precision updates are in progress. | **4/5 Live-Confirmed Fixed**, 1 open precision item (`%.4f`) in progress |
| **Wave 3 (Full 336Q Capacity Certification)** | `60` live jobs (`11,236` shots: `4` Verify4 + `54` Phase 3B + `2` S5 Physics) | Following Ojanvu Quantum Labs' 336Q multi-basis firmware upgrade: **4/4 Verify4 reproducers PASS**, **`336/336` qubits healthy** (median SPAM `0.00%`, max `1.25%`), **`168/168` parallel Bell pairs** (`F = 0.9982`, 10.5× crosstalk `ΔF = -0.00064`, `p = 0.167`), **2D `16×21 = 336Q` Cluster GME certified (`F_G ≥ 0.8672`, `p = 2.11e-9`)**, **1D `336Q` Cluster GME certified (`F_G ≥ 0.9844`, `p = 4.59e-15`)**, **336Q GHZ GME certified (`F_GHZ ≥ 0.8203`, `p = 2.12e-13`, exact `-1.0000` phase-flip control)**, `54/54` telemetry PASS, and `7Q k=2` non-Clifford cutting intact (`TVD = 0.0687`). | **Full 336Q GME Certified** (`P4` linear float64 still open) |

---

## 3. Wave 1 Baseline Hardware Capabilities (`GHZ 2Q–32Q`, `64-Layer Mirror`, `QEC`, & `4Q QFT`)

![Wave 1 Baseline Hardware Capabilities on Ojanvu Planck 2](figures/fig0_wave1_ghz_mirror_qec.png)

Before the Wave 2 compiler patch, Wave 1 established Planck 2's core multi-qubit, deep-circuit, and error-detection baseline across **41 public hardware benchmark jobs** (every receipt verifiable via [`cloud.ojanvu.com/verify`](https://cloud.ojanvu.com/verify)):

- **2Q–32Q GHZ Entanglement Scaling (200 live shots/width):** Maintained **`97.5%–100.0%` GHZ support** (`P(0…0) + P(1…1)`) all the way to **32 qubits** (`2Q: 99.0%`, `4Q: 97.5%`, `8Q: 100.0%`, `12Q: 100.0%`, `16Q: 100.0%`, `24Q: 98.0%`, **`32Q: 99.0%`**, 95% Wilson CI `[96.4%, 99.7%]`, `TVD = 0.015` vs MPS-100Q, classical fidelity `0.9947`, hardware time `2.695 s`, [`oj_job_cf8f212d5be74d22`](https://cloud.ojanvu.com/verify?job=oj_job_cf8f212d5be74d22)).
- **4Q Mirror-Circuit Depth Scaling (`depth = 2, 4, 8, 16, 32, 64` layers, 200 live shots/depth):** Achieved **`100.0%` survival probability** (`TVD = 0.0`, 95% CI `[98.1%, 100.0%]`, fitted error-per-layer `1 − λ = 0.0`) across all six depths up to **64 layers** ([`oj_job_57b7d3ec419d43d7`](https://cloud.ojanvu.com/verify?job=oj_job_57b7d3ec419d43d7), `2.149 s` hardware time).
- **QEC Code Survival & GKP Telemetry (200 live shots/code):** Achieved **`100.0%` logical survival** (95% CI `[98.1%, 100.0%]`) across all four tested stabilizer/repetition codes:
  - `[[4,2,2]]` error-detecting code: **`100.0%` logical / `100.0%` raw exact rate** (`400/400` GKP syndromes in Voronoi cell; [`oj_job_fe68e9e2beda4dce`](https://cloud.ojanvu.com/verify?job=oj_job_fe68e9e2beda4dce)),
  - Repetition `d = 3`: **`100.0%` logical / `99.0%` raw exact** ([`oj_job_b354e66ac5e44d4e`](https://cloud.ojanvu.com/verify?job=oj_job_b354e66ac5e44d4e)),
  - Repetition `d = 5`: **`100.0%` logical / `99.5%` raw exact** ([`oj_job_88c7bcc3bd3c4d6a`](https://cloud.ojanvu.com/verify?job=oj_job_88c7bcc3bd3c4d6a)),
  - Repetition `d = 7`: **`100.0%` logical / `98.5%` raw exact** ([`oj_job_961ceb4921de4949`](https://cloud.ojanvu.com/verify?job=oj_job_961ceb4921de4949)).
- **4Q QFT Roundtrip & Variational / Calibration Benchmarks:**
  - **4Q QFT Roundtrip:** **`100.0%` target probability** (`TVD = 0.0` vs exact MPS; [`oj_job_b04e10d847d2493d`](https://cloud.ojanvu.com/verify?job=oj_job_b04e10d847d2493d)).
  - **VQE-H2 (2Q, 9 Pauli circuit jobs):** Reached **`-1.1345 ± 0.0226 Ha`** vs exact `-1.1549 Ha` (`0.0204 Ha` error; [`oj_job_a108a45c70ee4420`](https://cloud.ojanvu.com/verify?job=oj_job_a108a45c70ee4420)).
  - **4-Node QAOA MaxCut:** Sampled exact optimal cut **`4.0 / 4.0`** (expected cut `1.750`; [`oj_job_28bb436a324b4089`](https://cloud.ojanvu.com/verify?job=oj_job_28bb436a324b4089)).
  - **2Q Bell Calibration Probe (100 shots):** **`1.0000` Bell correlation**, `0.0000` parity error, classical fidelity `0.9995` ([`oj_job_5aca2a64cd3c4e19`](https://cloud.ojanvu.com/verify?job=oj_job_5aca2a64cd3c4e19)).
  - **Wave 1 Pre-Patch Non-Clifford Diagnostic:** Wave 1 also candidly identified a pre-patch post-`CX` collapse on non-Clifford rotations (CHSH `S = 1.5700 ± 0.0673`; Grover 3Q `0.2344`, 4Q `0.0469`), directly prompting Ojanvu Quantum Labs' Wave 2 `HYBRID_CIRCUIT_CUTTING` compiler upgrade below.

Full Wave 1 CSV data: [`data/wave1_ghz_scaling.csv`](data/wave1_ghz_scaling.csv), [`data/wave1_mirror_depth.csv`](data/wave1_mirror_depth.csv), [`data/wave1_qec_codes.csv`](data/wave1_qec_codes.csv), [`data/wave1_chsh_baseline.csv`](data/wave1_chsh_baseline.csv), and [`data/wave1_algorithm_benchmarks.csv`](data/wave1_algorithm_benchmarks.csv).

---

## 4. Non-Clifford Circuit Verification (`HYBRID_CIRCUIT_CUTTING`)

![CHSH Bell Restoration and Circuit-Cutting Boundary](figures/fig1_chsh_and_circuit_cutting.png)

- **CHSH Bell Violation Restored (400 shots/setting, identical OpenQASM 2.0 circuits to Wave 1):**
  - Wave 1 pre-patch: `S = 1.5700 ± 0.0673` (`P(q[0] = 0) = 1.000` on `a'` settings).
  - Wave 2 post-patch (`HYBRID_CIRCUIT_CUTTING`): **`S = 2.8950 ± 0.0690`** (95% CI `[2.7598, 3.0302]`, **`z = +12.97σ`** above the classical LHV limit `2.0`, consistent within `+0.97σ` of the Tsirelson limit `2√2 ≈ 2.8284`; `P(q[0] = 0) = 0.4925–0.5175` across all 4 settings).
  - Verified Live Job IDs: [`oj_job_c96a3ac405d848e2`](https://cloud.ojanvu.com/verify?job=oj_job_c96a3ac405d848e2), [`oj_job_92a99d7147844042`](https://cloud.ojanvu.com/verify?job=oj_job_92a99d7147844042), [`oj_job_1044380902074924`](https://cloud.ojanvu.com/verify?job=oj_job_1044380902074924), [`oj_job_edae781ce19e4ab3`](https://cloud.ojanvu.com/verify?job=oj_job_edae781ce19e4ab3).
- **`cx; rz(0.7); cx` ZZ-Block Fusion:** A 4-qubit circuit containing 6 raw `CX` gates in 3 `cx; rz(0.7); cx` blocks fused cleanly into 3 ZZ cuts inside `HYBRID_CIRCUIT_CUTTING`, achieving **`TVD = 0.0532`** and **classical fidelity `0.9935`** ([`oj_job_5a549597ba0d4a55`](https://cloud.ojanvu.com/verify?job=oj_job_5a549597ba0d4a55)).
- **5-Cut Boundary Sweep (`k = 1..6`, 7Q non-Clifford, 128 shots):** `k = 1..5` stayed tightly accurate (`TVD = 0.0391–0.1077`), followed by a clear **`5.24×`** TVD transition at `k = 6` (`TVD = 0.3140`, [`oj_job_964151f0a5ba48b7`](https://cloud.ojanvu.com/verify?job=oj_job_964151f0a5ba48b7)). In Wave 2.5, `k = 6` now explicitly reports `execution_mode = "NATIVE_BLOCH_FALLBACK"` ([`oj_job_f5ac076ae403463e`](https://cloud.ojanvu.com/verify?job=oj_job_f5ac076ae403463e)), allowing client frameworks to detect out-of-regime circuits cleanly.

Full CSV data: [`data/wave2_chsh_and_cutting.csv`](data/wave2_chsh_and_cutting.csv).

---

## 5. Optical Coherent Solvers: Dense QUBO, Sparse BQM & 26×26 Linear Systems

![Optical Solvers QUBO BQM and 26x26 Linear Accuracy](figures/fig2_optical_solvers_qubo_bqm_linear.png)

### Dense QUBO (`/v1/solve/qubo`) & Sparse Cloud BQM (`/v1/solve/qubo/hybrid`)
- **Exact small-scale parity:** Verified exact ground energy at `N = 8` and `N = 16`, with identical results (`-65.0`) on upper-triangular and symmetric `Q` ([`oj_job_feee180ff1a54dc0`](https://cloud.ojanvu.com/verify?job=oj_job_feee180ff1a54dc0), [`oj_job_e1156c9013bc46f3`](https://cloud.ojanvu.com/verify?job=oj_job_e1156c9013bc46f3)).
- **512-Variable Dense QUBO (`130,816` couplings):** Beat matched multi-restart CPU Simulated Annealing (**`-195.8493` vs. `-194.7975`**, **`+0.54%`** energy advantage, `1,667 ms` hardware time, `0.0` energy verification discrepancy; [`oj_job_9e896175f8ae417d`](https://cloud.ojanvu.com/verify?job=oj_job_9e896175f8ae417d)).
- **Sparse Cloud BQM (3-regular MaxCut):** Beat CPU SA at:
  - `N = 200`: **`-268` vs. `-258`** (`+3.88%`, [`oj_job_d6ef1a2ba4e64c1a`](https://cloud.ojanvu.com/verify?job=oj_job_d6ef1a2ba4e64c1a)),
  - `N = 1,000`: **`-1,326` vs. `-1,271`** (`+4.33%`, [`oj_job_47a67ae46cab411b`](https://cloud.ojanvu.com/verify?job=oj_job_47a67ae46cab411b)),
  - `N = 5,000`: **`-6,477` vs. `-6,443`** (`+0.53%`, [`oj_job_d2eb817f78ed45c9`](https://cloud.ojanvu.com/verify?job=oj_job_d2eb817f78ed45c9)).
  - At `N = 10,000` ([`oj_job_bfe25ed9d50c4375`](https://cloud.ojanvu.com/verify?job=oj_job_bfe25ed9d50c4375)), capping `max_blocks = 6` covered `30.72%` optically (`-12,829` vs. `-12,903`).
- **Compact Hybrid Benchmark:** A 5-parameter hybrid quantum–classical classification benchmark executed live through `HYBRID_CIRCUIT_CUTTING` achieved **`10/10` (`1.000`)** test accuracy (vs. `0.700` for a 3-parameter classical linear baseline; 10 live jobs in [`data/verified_live_job_ids.json`](data/verified_live_job_ids.json)), and QUBO-32 feature selection reached `-201.642` (beating greedy `-199.624`, [`oj_job_7fb0a4b9c48a44a6`](https://cloud.ojanvu.com/verify?job=oj_job_7fb0a4b9c48a44a6)).

### 26×26 Coherent Linear System Solver (`/v1/solve/linear`)
- **Strong regime (exact-integer 1D Poisson PDEs, `N = 4..26`, up to `κ(A) = 294.8`):** Achieved **`2.37e-5` to `4.36e-5`** relative residual in **`12–99 ms`** hardware time ([`oj_job_97c947e1bce04fde`](https://cloud.ojanvu.com/verify?job=oj_job_97c947e1bce04fde) at `N = 26`), and `5.61e-4` on asymmetric `N = 16, κ = 10` ([`oj_job_ec5654d47dd24066`](https://cloud.ojanvu.com/verify?job=oj_job_ec5654d47dd24066)).
- **Honest limitation (dense `float64` systems with `κ(A) ≥ 100`):** Server-side `%.4f` serialization of `(A, b)` combined with `iterations = 10` yields `2.31e-2` relative residual and `42.9%` solution error on `cond_n16_k100` ([`oj_job_288d8975c3a14d73`](https://cloud.ojanvu.com/verify?job=oj_job_288d8975c3a14d73) in Wave 2; confirmed unchanged at `2.310e-2` in Wave 2.5 on [`oj_job_8c8a97e9b325489f`](https://cloud.ojanvu.com/verify?job=oj_job_8c8a97e9b325489f)). Ojanvu Quantum Labs confirmed a float64 precision update for `/v1/solve/linear` is currently in progress.

Full CSV data: [`data/wave2_qubo_bqm_ising.csv`](data/wave2_qubo_bqm_ising.csv) and [`data/wave2_linear_solver.csv`](data/wave2_linear_solver.csv).

---

## 6. Cross-Region Cloud Latency (Vietnam ↔ Mumbai) & Batch API Opportunity

![Cross-Region Cloud Latency Breakdown and Concurrency](figures/fig3_cloud_latency_and_batch_case.png)

Measured live from Vietnam to [**Ojanvu Quantum Cloud**](https://cloud.ojanvu.com) (`ap-south-1` Mumbai):
- **HTTP/2 Keep-Alive Transport:** Reduced `/health` median RTT by **`3.19×`** (`476.0 ms` cold HTTP/1.1 → **`149.4 ms`** warm HTTP/2) and shaved **`306 ms`** off live 64-shot Bell end-to-end execution (`2,666.0 ms` cold `hw 1,612 ms` → **`2,359.9 ms`** warm `hw 1,613 ms`).
- **Hardware Lease Serialization:** Dispatching 3 concurrent `128`-shot variational parameter-shift circuits ([`oj_job_4532bdb2ee8c44a0`](https://cloud.ojanvu.com/verify?job=oj_job_4532bdb2ee8c44a0), [`oj_job_c00755c57baa4da1`](https://cloud.ojanvu.com/verify?job=oj_job_c00755c57baa4da1), [`oj_job_75623245439b47a2`](https://cloud.ojanvu.com/verify?job=oj_job_75623245439b47a2)) achieved only **`1.064×`** wall-clock speedup (`11.16 s → 10.49 s`), proving that per-job lease serialization plus `4–5` polling RTTs (~`600–750 ms`) dominates iterative workloads.
- **4-Workload Concurrent Mixed Batch:** Running 4 diverse live workloads simultaneously (2Q non-Clifford cutting + 64-var QUBO + 16×16 Linear PDE + 4Q Clifford GHZ) completed cleanly in **`7.56 s`** (`p50 = 6.35 s`, `p95 = 7.54 s`, `4/4` completed with zero HTTP 429s).
- **Roadmap Impact:** Packing 3–5 small variational/inference circuits into a single optical lease via **`POST /v1/jobs/batch`** (confirmed on Ojanvu Quantum Labs' roadmap) can reduce wall-clock latency by an estimated **`3×–5×`** for iterative VQE and hybrid AI workloads with zero hardware changes.

Full CSV data: [`data/wave2_cloud_latency.csv`](data/wave2_cloud_latency.csv).

---

## 7. Cross-Platform Hardware Context & Wave 2.5 Post-Fix Verification Scorecard

![Cross-Platform Reference Context and Wave 2.5 Scorecard](figures/fig4_cross_platform_and_postfix_timeline.png)

Following Ojanvu Quantum Labs' rapid production deployment on `api.ojanvu.com` (2026-12-14), we executed **Wave 2.5** (`7` live jobs, `286` shots) using identical Wave 2 reproducers to directly verify every reported API finding:

| # | Wave 2 Finding | Wave 2.5 Live Measurement (`api.ojanvu.com`) | Live Job ID(s) | Status |
|---|---|---|---|---|
| **P1** | `/v1/solve/ising` sign convention vs. spec | Explicitly returns `"objective_convention": "H(s) = -s^T J s - h^T s (ferromagnetic minimization)"` (`E = -7`, `spins = [1, 1]`) | [`oj_job_38d5499cae27450a`](https://cloud.ojanvu.com/verify?job=oj_job_38d5499cae27450a) | **CONFIRMED FIXED** |
| **P2** | `/v1/solve/ising` ignored lower triangle of symmetric `J` (`-16.7` vs. `-8.7`, diff `8.0`) | Exact match: `upper = -16.7`, `symmetric = -16.7` (**`diff = 0.0`**) | [`oj_job_7934554258254330`](https://cloud.ojanvu.com/verify?job=oj_job_7934554258254330), [`oj_job_fd544651267e46dc`](https://cloud.ojanvu.com/verify?job=oj_job_fd544651267e46dc) | **CONFIRMED FIXED** |
| **P3** | `/v1/solve/qubo/hybrid` `2.0×` parent+child shot double-billing | `nominal = 10` → **`actual_delta = 10` (`1.00×`)**; Ojanvu also proactively refunded `+550` impacted shots | [`oj_job_318f5fdbc7fc4aa5`](https://cloud.ojanvu.com/verify?job=oj_job_318f5fdbc7fc4aa5) | **CONFIRMED FIXED** |
| **P5** | Silent `execution_mode: null` on `k ≥ 6` fallback & Clifford circuits | Explicit labels returned: `k = 6` → **`"NATIVE_BLOCH_FALLBACK"`** (`TVD = 0.2931`); 2Q Bell → **`"NATIVE_CLIFFORD_MBQC"`** (`TVD = 0.0625`) | [`oj_job_f5ac076ae403463e`](https://cloud.ojanvu.com/verify?job=oj_job_f5ac076ae403463e), [`oj_job_399d9848543a44c6`](https://cloud.ojanvu.com/verify?job=oj_job_399d9848543a44c6) | **CONFIRMED FIXED** |
| **P4** | `/v1/solve/linear` `%.4f` float formatting on dense `κ(A) ≥ 100` | `cond_n16_k100` (`iters = 10`) still formats inputs at `%.4f` (`exact_res = 2.310e-02`, `x_err = 42.9%`) | [`oj_job_8c8a97e9b325489f`](https://cloud.ojanvu.com/verify?job=oj_job_8c8a97e9b325489f) | **OPEN** *(float64 update in progress)* |

Full Wave 2.5 CSV & complete verified 4-wave job manifest (`179` public live jobs with `cloud.ojanvu.com/verify` links): [`data/wave2_5_postfix_verification.csv`](data/wave2_5_postfix_verification.csv) and [`data/verified_live_job_ids.json`](data/verified_live_job_ids.json).

---

## 8. Wave 3 — Full 336-Qubit Capacity Certification (Post-Firmware Flash, 60 Live Jobs, 11,236 Shots)

Following Ojanvu Quantum Labs' firmware upgrade resolving the >128-qubit X/Y stabilizer coherence cliff and restoring explicit `execution_mode` telemetry across all widths up to 336 qubits, we executed a third-party **60-job, 11,236-shot** full-capacity hardware certification campaign on **Ojanvu Planck 2** (`alpha`, `device_id: qpu_254f9eac3455`, `bit_order="msb"`, native `cz` & `sdg; h`). Every `provider_job_id` below is publicly verifiable on [`cloud.ojanvu.com/verify`](https://cloud.ojanvu.com/verify).

### 1. Post-Flash Fail-Closed Verification Gate (`4` jobs, `96` shots)

All 4 prior failing reproducers passed cleanly on the first run with explicit `NATIVE_CLIFFORD_MBQC` telemetry:

| Reproducer Circuit | Width / Gates | Shots | Execution Mode | HW Time (s) | Metric | Result | Live Job ID |
|---|---:|---:|---|---:|---|---:|---|
| 192Q Parallel Bell `XX` | `192Q` / `384` | `24` | `NATIVE_CLIFFORD_MBQC` | `2.36` | `mean_xx` | **`+1.0000`** | [`oj_job_211092b406074b72`](https://cloud.ojanvu.com/verify?job=oj_job_211092b406074b72) |
| 336Q Parallel Bell `XX` | `336Q` / `672` | `24` | `NATIVE_CLIFFORD_MBQC` | `3.50` | `mean_xx` | **`+0.9990`** | [`oj_job_afd0accfc16f4ab6`](https://cloud.ojanvu.com/verify?job=oj_job_afd0accfc16f4ab6) |
| 336Q Parallel Bell `YY` (`sdg; h`) | `336Q` / `1,008` | `24` | `NATIVE_CLIFFORD_MBQC` | `4.28` | `mean_yy` | **`-1.0000`** | [`oj_job_83fc0f44f7b94276`](https://cloud.ojanvu.com/verify?job=oj_job_83fc0f44f7b94276) |
| 336Q 2D `16x21` Cluster (`cz`) | `336Q` / `1,139` | `24` | `NATIVE_CLIFFORD_MBQC` | `12.77` | `mean_kv_a` | **`+1.0000`** | [`oj_job_31a5a20ea8e24e16`](https://cloud.ojanvu.com/verify?job=oj_job_31a5a20ea8e24e16) |

---

### 2. Full 336-Qubit Capacity Certification (`Phase 3B`: `54` jobs, `11,008` shots)

- **S1 — Full-336Q Addressability & SPAM Map (`6` patterns x `128` shots = `768` shots, `NATIVE_OPTICAL_1Q`):**
  - **`336 / 336` qubits healthy** (threshold `15%`): median `e_Z = 0.0000`, max `e_Z = 0.0125` (`1.25%` at `q[277]`), median `e_X = 0.0000`, max `e_X = 0.0000` (`640` Z shots and `128` X shots per channel).
  - ![336-Qubit SPAM Error Map](figures/h5_w3_fig1_spam336.png)

- **S2 — 168 Parallel Bell Pairs & 10.5x Crosstalk Differential (`18` jobs x `256` shots = `4,608` shots):**
  - **336Q Even (`168` parallel Bell pairs):** mean `F = 0.9982`, min `F = 0.9902` — **`168 / 168` certified entangled** under both strict Bonferroni (`alpha / 168 = 2.98e-4`) and Benjamini-Hochberg FDR (`q <= 0.05`).
  - **336Q Odd-Shifted (`168` shifted pairs wrapping across the register):** mean `F = 0.9953`, min `F = 0.9863` — **`168 / 168` certified entangled** (Bonferroni & BH FDR).
  - **10.5x Crosstalk Differential (`32Q Isolated` vs `336Q Simultaneous`):** `F_32Q_iso = 0.9976` vs `F_336Q_sim = 0.9982` (`Delta_F_xtalk = -0.00064`, Welch `t = -1.44`, `p = 0.167`, Mann-Whitney U `p = 0.087`) — **zero statistically significant crosstalk degradation across all 336 optical channels**.
  - ![168 Parallel Bell Pairs and Crosstalk Audit](figures/h5_w3_fig2_bell168_crosstalk.png)

- **S3 — 1D Chain & 2D Lattice Bipartite Cluster-State GME Witnesses (`16` jobs x `128` shots = `2,048` shots):**
  - **2D `16x21 = 336Q` Lattice (`635` native `CZ` edges):** mean local stabilizer `<K_v> = 0.9967` (min `0.9375`), **`635 / 635` edges entangled** (`W_uv > 1`), `P_A = 0.9766`, `P_B = 0.8906`, **certified global GME bound `F_G >= 0.8672 +/- 0.0307`** (`p = 2.11e-09`). All four 2D lattices (`8x8`, `8x16`, `16x16`, `16x21`) certified GME (`F_G >= 0.867–0.984`).
  - **1D `336Q` Chain (`335` native `CZ` edges):** mean `<K_v> = 0.9998`, **certified global GME bound `F_G >= 0.9844 +/- 0.0110`** (`p = 4.59e-15`).
  - *Candid hardware observation:* On the intermediate `1d_256` run, all `255/255` edges remained locally entangled (`mean <K_v> = 0.9764`), but transient optical shot-level errors reduced the strict all-vertex joint probability `P_B = 0.3438`, lowering the global union bound `P_A + P_B - 1 = 0.0547` below `0.50`.
  - ![2D 16x21 Cluster State Stabilizers and GME Scaling](figures/h5_w3_fig3_cluster2d_16x21.png)

- **S4 — GHZ Genuine Multipartite Entanglement Scaling `32Q -> 336Q` & Phase-Flip Negative Controls (`14` jobs x `256` shots = `3,584` shots):**
  - **Flagship `336Q` GHZ State:** `P_Z = 0.8242`, `<X^336>+ = +0.9922`, **`F_GHZ >= 0.8203 +/- 0.0241`** (`p = 2.12e-13`, **GME Certified at 336Q!**).
  - **Phase-Flip Negative Controls (`|GHZ_N^->`):** Exact sign flip **`<X^N>- = -1.0000`** across all tested widths (`64Q, 128Q, 256Q, 336Q`), ruling out classical bitstring-mixture or unentangled spoofing.
  - *Candid hardware observation:* Across leases, `32Q` (`F >= 1.000`), `128Q` (`F >= 0.996`), and `336Q` (`F >= 0.820`) achieved strong certified GME, while `64Q` (`P_Z = 0.555`, `p = 0.108`) and `256Q` (`P_Z = 0.570`, `p = 0.056`) showed low-weight Z-basis bit-flip errors (`Hamming distance 1-5` from `0^N`/`1^N`, ~46% `HD=1` and ~54% `HD=2-5`, plus `0^N`/`1^N` asymmetry) despite exact `<X^N>+ = +1.0000` and `<X^N>- = -1.0000`.
  - ![336Q GHZ GME Scaling and Phase-Flip Negative Controls](figures/h5_w3_fig4_ghz_gme_336.png)

- **S5 — Telemetry & Physics Integrity (`54/54` telemetry PASS + `2` cross-check probes, `132` shots):**
  - **S5 Telemetry Audit:** **`54 / 54` Phase 3B jobs PASSED** exact bitstring length (`32..336`), shot conservation, and explicit `execution_mode` (`NATIVE_OPTICAL_1Q` for S1, `NATIVE_CLIFFORD_MBQC` for S2–S4).
  - **Non-Clifford `HYBRID_CIRCUIT_CUTTING` Regression Check (`7Q`, `k=2` cuts, `rz(0.3)`, `32` shots):** Confirmed **`execution_mode = "HYBRID_CIRCUIT_CUTTING"`** and **`TVD = 0.0687`** vs exact statevector ([`oj_job_87efdd5abb0d4a64`](https://cloud.ojanvu.com/verify?job=oj_job_87efdd5abb0d4a64)), verifying that non-Clifford circuit cutting remains fully intact alongside the new 336Q stabilizer firmware.
  - **Wave 2.5 Open Item `P4` (`/v1/solve/linear` dense `cond_n16_k100`, `iters = 10`):** Re-checked on [`oj_job_093c109a1bad4e1f`](https://cloud.ojanvu.com/verify?job=oj_job_093c109a1bad4e1f) (`exact_float64_rel_residual = 2.311e-02`, `x_err = 42.9%`), confirming the server-side float64 precision upgrade is still pending as noted on the roadmap.

Full scrubbed Wave 3 data & machine-readable profile: [`data/planck2_336q_profile.json`](data/planck2_336q_profile.json), [`data/wave3_s1_spam_336q.csv`](data/wave3_s1_spam_336q.csv), [`data/wave3_s2_bell_pairs.csv`](data/wave3_s2_bell_pairs.csv), [`data/wave3_s3_cluster_gme.csv`](data/wave3_s3_cluster_gme.csv), [`data/wave3_s4_ghz_scaling.csv`](data/wave3_s4_ghz_scaling.csv), and [`data/verified_live_job_ids.json`](data/verified_live_job_ids.json).

---

## 9. Acknowledgments & Official Hardware References

Special thanks to **Siddhu Chelluru** and the [**Ojanvu Quantum Labs**](https://www.ojanvu.com) engineering team for providing direct hardware access to **Ojanvu Planck 2 (Room-Temperature Quantum Computer)** through [**Ojanvu Quantum Cloud**](https://cloud.ojanvu.com), proactively monitoring runs, rapidly shipping and verifying compiler & API improvements, and welcoming transparent, evidence-first hardware benchmarking from young researchers.

- **Organization:** [Ojanvu Quantum Labs](https://www.ojanvu.com)
- **Hardware:** Ojanvu Planck 2 (Room-Temperature Quantum Computer)
- **Cloud & Public Verification:** [Ojanvu Quantum Cloud](https://cloud.ojanvu.com) · [Public Receipt Verifier](https://cloud.ojanvu.com/verify)
- **Featured Validation Page:** [Bui Phi Hung — QOSys Planck 2 Validation](https://www.ojanvu.com/research/validations/bui-phi-hung-qosys-planck2-validation/)

---

**Citation / Credit:**  
**Bui Phi Hung** — *Young Researcher & Creator of QOSys (Vietnam)*  
GitHub: [https://github.com/Thien-y1502/qosys](https://github.com/Thien-y1502/qosys) · Website: [https://albuspotter.vercel.app/](https://albuspotter.vercel.app/)
