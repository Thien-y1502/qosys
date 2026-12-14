# Ojanvu Planck 2 (`alpha`) — Hardware Validation & QOSys Integration Report

![Thank You, Ojanvu Quantum Cloud](figures/thank_you_ojanvu_planck2.png)

- **Author:** **Bui Phi Hung** — *Young Researcher & Creator of QOSys (Vietnam)*
- **Project Repository:** [https://github.com/Thien-y1502/qosys](https://github.com/Thien-y1502/qosys)
- **Project Website:** [https://albuspotter.vercel.app/](https://albuspotter.vercel.app/)
- **Hardware Under Test:** Ojanvu Planck 2 (`alpha`, `device_id: qpu_254f9eac3455`, 336Q Optical Quantum Processor, `ap-south-1` Mumbai)
- **Audit Scope:** Three live empirical waves (**Wave 1 Baseline → Wave 2 Compiler Patch, Optical Solvers & Latency → Wave 2.5 Live API Post-Fix Verification**) backed by **78 verified live provider job IDs** and reproducible CSV tables in [`data/`](data/).

> **Transparency & Reproducibility Note:** Every quantitative result, confidence interval, residual, latency measurement, and `provider_job_id` in this public report comes directly from live executions on Ojanvu Planck 2 (`api.ojanvu.com`). All positive wins, hardware operating boundaries, and remaining precision limitations are reported candidly.

---

## 1. Purpose of Testing & QOSys Integration

We integrated **Ojanvu Planck 2 (`alpha`)** as a live remote optical quantum backend within **QOSys** ([`Thien-y1502/qosys`](https://github.com/Thien-y1502/qosys)) to evaluate real-world end-to-end workloads beyond toy single-circuit demos:

1. **Non-Clifford Entanglement & Compiler Fidelity:** Re-verifying CHSH Bell inequality violations, multi-cut non-Clifford circuit accuracy (`k = 1..6` cuts), and `cx; rz(θ); cx` ZZ-block fusion following Ojanvu's `HYBRID_CIRCUIT_CUTTING` deployment.
2. **Large-Scale Optical Coherent Solvers:** Benchmarking Planck 2's native optical solvers — **512-variable dense QUBO** (`130,816` couplings), **up to 10,000-variable sparse BQM**, **Ising spin glass**, and the **26×26 Coherent Linear System Solver** — against matched classical baselines (multi-restart CPU Simulated Annealing and NumPy `float64`).
3. **Cross-Region Cloud Latency & Concurrency (Vietnam ↔ Mumbai):** Measuring HTTP/1.1 vs. persistent HTTP/2 keep-alive round-trip time, live QPU end-to-end latency, concurrent variational parameter-shift dispatch, and mixed 4-workload concurrency.
4. **Compact Hybrid Quantum–Classical Inference:** Evaluating a compact 5-parameter hybrid quantum–classical classification benchmark executed live through `HYBRID_CIRCUIT_CUTTING` alongside QUBO-32 feature selection.

---

## 2. Executive Summary Across All Three Waves

| Milestone | Key Empirical Findings (Live Planck 2 Hardware) | Outcome |
|---|---|---|
| **Wave 1 (Baseline)** | Characterized GHZ scaling (`2Q–32Q`), Mirror depth, and GKP QEC telemetry; diagnosed a post-`CX` `q[0]` marginal collapse limiting CHSH to `S = 1.5700 ± 0.0673`. | Root cause reported to Ojanvu engineering |
| **Wave 2 (Patch & Solvers)** | Confirmed Ojanvu's `HYBRID_CIRCUIT_CUTTING` patch restored CHSH to **`S = 2.8950 ± 0.0690`** (`+12.97σ > 2.0`), mapped the `k = 5 → 6` cut boundary (`5.24×` TVD step), verified optical QUBO (`N = 512`) & BQM (`N = 200..5,000`) wins over CPU SA, profiled Vietnam ↔ Mumbai HTTP/2 (`3.19×` RTT speedup), and logged 5 deterministic API/solver findings + `POST /v1/jobs/batch` proposal. | Patch verified; 5 API issues & batch proposal shared |
| **Wave 2.5 (Post-Fix Audit)** | Directly re-tested all 5 reported API findings on `api.ojanvu.com` (`286` live shots, `7` live jobs): **4 of 5 fixes confirmed live** (`ising` explicit ferromagnetic convention, `ising` symmetric `J` exact parity `diff = 0.0`, `qubo/hybrid` billing reduced `2.0× → 1.0×`, explicit `NATIVE_CLIFFORD_MBQC` & `NATIVE_BLOCH_FALLBACK` execution modes); Ojanvu also noted `POST /v1/jobs/batch` on their roadmap and refunded `+550` impacted shots. One item (`%.4f` float formatting in `/v1/solve/linear` for dense `κ(A) ≥ 100`) remains open. | **4/5 Live-Confirmed Fixed**, 1 open item documented candidly |

---

## 3. Non-Clifford Circuit Verification (`HYBRID_CIRCUIT_CUTTING`)

![CHSH Bell Restoration and Circuit-Cutting Boundary](figures/fig1_chsh_and_circuit_cutting.png)

- **CHSH Bell Violation Restored (400 shots/setting, identical OpenQASM 2.0 circuits to Wave 1):**
  - Wave 1 pre-patch: `S = 1.5700 ± 0.0673` (`P(q[0] = 0) = 1.000` on `a'` settings).
  - Wave 2 post-patch (`HYBRID_CIRCUIT_CUTTING`): **`S = 2.8950 ± 0.0690`** (95% CI `[2.7598, 3.0302]`, **`z = +12.97σ`** above the classical LHV limit `2.0`, consistent within `+0.97σ` of the Tsirelson limit `2√2 ≈ 2.8284`; `P(q[0] = 0) = 0.4925–0.5175` across all 4 settings).
  - Verified Live Job IDs: `oj_job_c96a3ac405d848e2`, `oj_job_92a99d7147844042`, `oj_job_1044380902074924`, `oj_job_edae781ce19e4ab3`.
- **`cx; rz(0.7); cx` ZZ-Block Fusion:** A 4-qubit circuit containing 6 raw `CX` gates in 3 `cx; rz(0.7); cx` blocks fused cleanly into 3 ZZ cuts inside `HYBRID_CIRCUIT_CUTTING`, achieving **`TVD = 0.0532`** and **classical fidelity `0.9935`** (`oj_job_5a549597ba0d4a55`).
- **5-Cut Boundary Sweep (`k = 1..6`, 7Q non-Clifford, 128 shots):** `k = 1..5` stayed tightly accurate (`TVD = 0.0391–0.1077`), followed by a clear **`5.24×`** TVD transition at `k = 6` (`TVD = 0.3140`, `oj_job_964151f0a5ba48b7`). In Wave 2.5, `k = 6` now explicitly reports `execution_mode = "NATIVE_BLOCH_FALLBACK"` (`oj_job_f5ac076ae403463e`), allowing client frameworks to detect out-of-regime circuits cleanly.

Full CSV data: [`data/wave2_chsh_and_cutting.csv`](data/wave2_chsh_and_cutting.csv).

---

## 4. Optical Coherent Solvers: Dense QUBO, Sparse BQM & 26×26 Linear Systems

![Optical Solvers QUBO BQM and 26x26 Linear Accuracy](figures/fig2_optical_solvers_qubo_bqm_linear.png)

### Dense QUBO (`/v1/solve/qubo`) & Sparse Cloud BQM (`/v1/solve/qubo/hybrid`)
- **Exact small-scale parity:** Verified exact ground energy at `N = 8` and `N = 16`, with identical results (`-65.0`) on upper-triangular and symmetric `Q` (`oj_job_feee180ff1a54dc0`, `oj_job_e1156c9013bc46f3`).
- **512-Variable Dense QUBO (`130,816` couplings):** Beat matched multi-restart CPU Simulated Annealing (**`-195.8493` vs. `-194.7975`**, **`+0.54%`** energy advantage, `1,667 ms` hardware time, `0.0` energy verification discrepancy; `oj_job_9e896175f8ae417d`).
- **Sparse Cloud BQM (3-regular MaxCut):** Beat CPU SA at:
  - `N = 200`: **`-268` vs. `-258`** (`+3.88%`, `oj_job_d6ef1a2ba4e64c1a`),
  - `N = 1,000`: **`-1,326` vs. `-1,271`** (`+4.33%`, `oj_job_47a67ae46cab411b`),
  - `N = 5,000`: **`-6,477` vs. `-6,443`** (`+0.53%`, `oj_job_d2eb817f78ed45c9`).
  - At `N = 10,000` (`oj_job_bfe25ed9d50c4375`), capping `max_blocks = 6` covered `30.72%` optically (`-12,829` vs. `-12,903`).
- **Compact Hybrid Benchmark:** A 5-parameter hybrid quantum–classical classification benchmark executed live through `HYBRID_CIRCUIT_CUTTING` achieved **`10/10` (`1.000`)** test accuracy (vs. `0.700` for a 3-parameter classical linear baseline; 10 live jobs in [`data/verified_live_job_ids.json`](data/verified_live_job_ids.json)), and QUBO-32 feature selection reached `-201.642` (beating greedy `-199.624`, `oj_job_7fb0a4b9c48a44a6`).

### 26×26 Coherent Linear System Solver (`/v1/solve/linear`)
- **Strong regime (exact-integer 1D Poisson PDEs, `N = 4..26`, up to `κ(A) = 294.8`):** Achieved **`2.37e-5` to `4.36e-5`** relative residual in **`12–99 ms`** hardware time (`oj_job_97c947e1bce04fde` at `N = 26`), and `5.61e-4` on asymmetric `N = 16, κ = 10` (`oj_job_ec5654d47dd24066`).
- **Honest limitation (dense `float64` systems with `κ(A) ≥ 100`):** Server-side `%.4f` serialization of `(A, b)` combined with `iterations = 10` yields `2.31e-2` relative residual and `42.9%` solution error on `cond_n16_k100` (`oj_job_288d8975c3a14d73` in Wave 2; confirmed unchanged at `2.310e-2` in Wave 2.5 on `oj_job_8c8a97e9b325489f`). Switching serialization from `%.4f` to `%.15g` would immediately remove this precision bottleneck.

Full CSV data: [`data/wave2_qubo_bqm_ising.csv`](data/wave2_qubo_bqm_ising.csv) and [`data/wave2_linear_solver.csv`](data/wave2_linear_solver.csv).

---

## 5. Cross-Region Cloud Latency (Vietnam ↔ Mumbai) & Batch API Opportunity

![Cross-Region Cloud Latency Breakdown and Concurrency](figures/fig3_cloud_latency_and_batch_case.png)

Measured live from Vietnam to Ojanvu's `ap-south-1` (Mumbai) endpoint:
- **HTTP/2 Keep-Alive Transport:** Reduced `/health` median RTT by **`3.19×`** (`476.0 ms` cold HTTP/1.1 → **`149.4 ms`** warm HTTP/2) and shaved **`306 ms`** off live 64-shot Bell end-to-end execution (`2,666.0 ms` cold `hw 1,612 ms` → **`2,359.9 ms`** warm `hw 1,613 ms`).
- **Hardware Lease Serialization:** Dispatching 3 concurrent `128`-shot variational parameter-shift circuits (`oj_job_4532bdb2ee8c44a0`, `oj_job_c00755c57baa4da1`, `oj_job_75623245439b47a2`) achieved only **`1.064×`** wall-clock speedup (`11.16 s → 10.49 s`), proving that per-job lease serialization plus `4–5` polling RTTs (~`600–750 ms`) dominates iterative workloads.
- **4-Workload Concurrent Mixed Batch:** Running 4 diverse live workloads simultaneously (2Q non-Clifford cutting + 64-var QUBO + 16×16 Linear PDE + 4Q Clifford GHZ) completed cleanly in **`7.56 s`** (`p50 = 6.35 s`, `p95 = 7.54 s`, `4/4` completed with zero HTTP 429s).
- **Roadmap Impact:** Packing 3–5 small variational/inference circuits into a single optical lease via **`POST /v1/jobs/batch`** (now noted on Ojanvu's roadmap) can reduce wall-clock latency by an estimated **`3×–5×`** for iterative VQE and hybrid AI workloads with zero hardware changes.

Full CSV data: [`data/wave2_cloud_latency.csv`](data/wave2_cloud_latency.csv).

---

## 6. Cross-Platform Hardware Context & Wave 2.5 Post-Fix Verification Scorecard

![Cross-Platform Reference Context and Wave 2.5 Scorecard](figures/fig4_cross_platform_and_postfix_timeline.png)

Following Ojanvu's rapid production deployment on `api.ojanvu.com` (2026-12-14), we executed **Wave 2.5** (`7` live jobs, `286` shots) using identical Wave 2 reproducers to directly verify every reported API finding:

| # | Wave 2 Finding | Wave 2.5 Live Measurement (`api.ojanvu.com`) | Live Job ID(s) | Status |
|---|---|---|---|---|
| **P1** | `/v1/solve/ising` sign convention vs. spec | Explicitly returns `"objective_convention": "H(s) = -s^T J s - h^T s (ferromagnetic minimization)"` (`E = -7`, `spins = [1, 1]`) | `oj_job_38d5499cae27450a` | **CONFIRMED FIXED** |
| **P2** | `/v1/solve/ising` ignored lower triangle of symmetric `J` (`-16.7` vs. `-8.7`, diff `8.0`) | Exact match: `upper = -16.7`, `symmetric = -16.7` (**`diff = 0.0`**) | `oj_job_7934554258254330`, `oj_job_fd544651267e46dc` | **CONFIRMED FIXED** |
| **P3** | `/v1/solve/qubo/hybrid` `2.0×` parent+child shot double-billing | `nominal = 10` → **`actual_delta = 10` (`1.00×`)**; Ojanvu also proactively refunded `+550` impacted shots | `oj_job_318f5fdbc7fc4aa5` | **CONFIRMED FIXED** |
| **P5** | Silent `execution_mode: null` on `k ≥ 6` fallback & Clifford circuits | Explicit labels returned: `k = 6` → **`"NATIVE_BLOCH_FALLBACK"`** (`TVD = 0.2931`); 2Q Bell → **`"NATIVE_CLIFFORD_MBQC"`** (`TVD = 0.0625`) | `oj_job_f5ac076ae403463e`, `oj_job_399d9848543a44c6` | **CONFIRMED FIXED** |
| **P4** | `/v1/solve/linear` `%.4f` float formatting on dense `κ(A) ≥ 100` | `cond_n16_k100` (`iters = 10`) still formats inputs at `%.4f` (`exact_res = 2.310e-02`, `x_err = 42.9%`) | `oj_job_8c8a97e9b325489f` | **OPEN** *(recommended `%.15g` upgrade)* |

Full Wave 2.5 CSV & complete verified job manifest: [`data/wave2_5_postfix_verification.csv`](data/wave2_5_postfix_verification.csv) and [`data/verified_live_job_ids.json`](data/verified_live_job_ids.json).

---

## 7. Acknowledgments

Special thanks to **Siddhu Chelluru** and the **Ojanvu Quantum Cloud** team for providing direct hardware access to **Ojanvu Planck 2 (`alpha`)**, proactively monitoring runs, rapidly shipping and verifying compiler & API improvements, and welcoming transparent, evidence-first hardware benchmarking from young researchers.

---

**Citation / Credit:**  
**Bui Phi Hung** — *Young Researcher & Creator of QOSys (Vietnam)*  
GitHub: [https://github.com/Thien-y1502/qosys](https://github.com/Thien-y1502/qosys) · Website: [https://albuspotter.vercel.app/](https://albuspotter.vercel.app/)
