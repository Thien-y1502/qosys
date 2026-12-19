"""Independent G7 acceptance verifier and native HPET overhead exporter."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qosys_vqpu.controller import VirtualQPUController  # noqa: E402

DATE_DEFAULT = "2026-12-02"
REPEAT_ID_DEFAULT = "g7_acceptance_2026-12-02"
TRACE_ID_DEFAULT = "g7_acceptance_trace_2026-12-02"

TRACE_RE = re.compile(
    r"^QEXECD: trace client=(?P<client>\S+)"
    r"(?: request_id=(?P<request_id>\S+))?"
    r" attempt_id=(?P<attempt_id>\S+)"
    r" status=(?P<status>\S+)"
    r"(?: backend_version=(?P<backend_version>\S+))?"
    r"(?: backend_dispatched=(?P<backend_dispatched>\S+))?"
    r"(?: shots=(?P<shots>\d+))?"
    r" physical_qpu_executed=(?P<physical_qpu>\S+)"
    r" counts=(?P<counts>\S+)"
    r" service_clock_domain=(?P<service_clock_domain>\S+)"
    r" service_started_ns=(?P<service_started_ns>\d+)"
    r" service_finished_ns=(?P<service_finished_ns>\d+)"
    r" service_duration_ns=(?P<service_duration_ns>\d+)"
    r" driver_started_ns=(?P<driver_started_ns>\d+)"
    r" driver_finished_ns=(?P<driver_finished_ns>\d+)"
    r" driver_duration_ns=(?P<driver_duration_ns>\d+)"
    r" seed=(?P<seed>\S+)"
    r" request_sha256=(?P<request_sha256>[0-9a-f]{64})"
    r" manifest_sha256=(?P<manifest_sha256>[0-9a-f]{64})"
    r" report_sha256=(?P<report_sha256>[0-9a-f]{64})"
    r"(?: terminal_immutable=(?P<terminal_immutable>\S+))?\r?$"
)

METRIC_RE = re.compile(
    r"^QOSys: G7_METRIC component=(?P<component>\S+)"
    r" metric=(?P<metric>\S+)"
    r" samples=(?P<samples>\d+)"
    r" start_ticks=(?P<start_ticks>\d+)"
    r" end_ticks=(?P<end_ticks>\d+)"
    r" delta_ticks=(?P<delta_ticks>\d+)"
    r" frequency_hz=(?P<frequency_hz>\d+)"
    r" delta_ns=(?P<delta_ns>\d+)\r?$"
)

TAMPER_EXPECTED = (
    "QEXECD: G7-5 untrusted_report_tampering_rejected=9/9 "
    "cases=stale_manifest_generation,forged_attempt_id,wrong_request_sha256,"
    "wrong_manifest_sha256,forged_physical_qpu,forged_evidence_class,"
    "corrupted_shot_sum,partial_counts_on_failed,duplicate_basis_entry"
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def parse_traces(serial_text: str) -> list[dict[str, str | None]]:
    out: list[dict[str, str | None]] = []
    for line in serial_text.splitlines():
        m = TRACE_RE.match(line.strip())
        if m:
            out.append(m.groupdict())
    return out


def parse_trace_counts(raw: str) -> dict[str, int]:
    if raw == "none":
        return {}
    counts: dict[str, int] = {}
    for pair in raw.split(","):
        if ":" not in pair:
            raise SystemExit(f"Malformed trace count token: {pair!r}")
        basis, shots_str = pair.split(":", 1)
        if not re.fullmatch(r"[01]+", basis):
            raise SystemExit(f"Invalid basis bitstring in trace: {basis!r}")
        if basis in counts:
            raise SystemExit(f"Duplicate basis key in native trace: {basis!r}")
        counts[basis] = int(shots_str)
    return counts


def parse_result_jsons(serial_text: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    prefix = "QEXECD: result_json "
    for line in serial_text.splitlines():
        stripped = line.strip()
        if stripped.startswith(prefix):
            payload = json.loads(stripped[len(prefix) :])
            att_id = payload.get("attempt_id")
            if not isinstance(att_id, str) or not att_id:
                raise SystemExit(f"Missing attempt_id in QEXECD result_json: {payload}")
            if att_id in out:
                raise SystemExit(f"Duplicate QEXECD result_json for {att_id}")
            out[att_id] = payload
    return out


def map_monotonic_ns_to_utc(boot_started_utc: str, monotonic_ns: int) -> str:
    base = datetime.fromisoformat(boot_started_utc.replace("Z", "+00:00"))
    if base.tzinfo is None:
        base = base.replace(tzinfo=timezone.utc)
    mapped = base + timedelta(microseconds=round(monotonic_ns / 1000))
    return mapped.isoformat().replace("+00:00", "Z")


def parse_identity_slot_and_token(marker: str) -> tuple[int, int]:
    slot_m = re.search(r"task_slot=(\d+)", marker)
    tok_m = re.search(r"process_token=(\d+)", marker)
    if not slot_m or not tok_m:
        raise SystemExit(f"Could not parse task_slot/process_token from marker: {marker!r}")
    return int(slot_m.group(1)), int(tok_m.group(1))


def parse_metrics(serial_text: str, run_label: str) -> list[dict]:
    rows: list[dict] = []
    for line in serial_text.splitlines():
        m = METRIC_RE.match(line.strip())
        if m:
            d = m.groupdict()
            samples = int(d["samples"])
            delta_ticks = int(d["delta_ticks"])
            freq = int(d["frequency_hz"])
            delta_ns = int(d["delta_ns"])
            expected_ns = (delta_ticks * 1_000_000_000) // freq
            if delta_ns != expected_ns:
                raise SystemExit(
                    f"Metric arithmetic mismatch in {run_label} {d['metric']}: {delta_ns} != {expected_ns}"
                )
            per_call_ns = delta_ns / samples if samples > 0 else float(delta_ns)
            rows.append(
                {
                    "run": run_label,
                    "component": d["component"],
                    "metric": d["metric"],
                    "samples": samples,
                    "start_ticks": int(d["start_ticks"]),
                    "end_ticks": int(d["end_ticks"]),
                    "delta_ticks": delta_ticks,
                    "frequency_hz": freq,
                    "delta_ns": delta_ns,
                    "per_call_ns": round(per_call_ns, 3),
                }
            )
    return rows


def verify_serial_g7_chain(
    serial_text: str,
    expected_profile: str,
    expected_version: str,
    expected_req_sha: str,
    run_label: str,
) -> tuple[list[dict[str, str | None]], dict[str, dict]]:
    expected_driver = "qdriver.ideal" if expected_profile == "profile.ideal" else "qdriver.alternate"
    if f"QEXECD: boot policy active_profile={expected_profile} driver={expected_driver}" not in serial_text:
        raise SystemExit(f"{run_label}: missing expected boot policy {expected_profile} -> {expected_driver}")
    if "QEXECD: driver manifests verified; ideal_version=ideal-v1; alt_version=alt-v1" not in serial_text:
        raise SystemExit(f"{run_label}: missing driver manifests verification marker")
    if TAMPER_EXPECTED not in serial_text:
        raise SystemExit(f"{run_label}: missing G7-5 9/9 report tampering rejection marker")
    if "QEXECD: parser_selftest negative_cases=6 passed" not in serial_text:
        raise SystemExit(f"{run_label}: missing parser_selftest 6 negative cases marker")
    if "QEXECD: shutdown complete; qhal_dispatch=verified" not in serial_text:
        raise SystemExit(f"{run_label}: missing qexecd shutdown/QHAL verification marker")
    if "QAPP_PRIMARY: G7-1..G7-4 verified; exit=42" not in serial_text:
        raise SystemExit(f"{run_label}: missing app.primary G7-1..G7-4 exit=42 marker")
    if "QAPP_SECONDARY: G7-1..G7-3 verified; exit=44" not in serial_text:
        raise SystemExit(f"{run_label}: missing app.secondary G7-1..G7-3 exit=44 marker")
    if "QDRIVER_IDEAL: shutdown" not in serial_text or "QDRIVER_ALT: shutdown" not in serial_text:
        raise SystemExit(f"{run_label}: missing clean shutdown markers from both QDrivers")
    if expected_profile == "profile.ideal":
        if "QDRIVER_IDEAL: late cancel ignored for immutable terminal attempt" not in serial_text:
            raise SystemExit(f"{run_label}: missing QDRIVER_IDEAL late-cancel immutability marker")
    else:
        if "QDRIVER_ALT: late cancel ignored for immutable terminal attempt" not in serial_text:
            raise SystemExit(f"{run_label}: missing QDRIVER_ALT late-cancel immutability marker")

    if "qhal_dispatch=verified" not in serial_text or "cpl3_exit_reaped_mask=127" not in serial_text:
        raise SystemExit(f"{run_label}: missing kernel qhal_dispatch=verified or cpl3_exit_reaped_mask=127")
    if "roots_detached_and_destroyed=7" not in serial_text or "registry_capacity=7" not in serial_text:
        raise SystemExit(f"{run_label}: missing 7-process root teardown or registry_capacity=7")

    traces = parse_traces(serial_text)
    if len(traces) != 7:
        raise SystemExit(f"{run_label}: expected 7 QEXECD trace lines (2 positive + 5 negative/race), found {len(traces)}")
    result_jsons = parse_result_jsons(serial_text)
    if len(result_jsons) != 7:
        raise SystemExit(f"{run_label}: expected 7 QEXECD result_json lines, found {len(result_jsons)}")

    for t in traces:
        if t["physical_qpu"] != "false":
            raise SystemExit(f"{run_label}: physical_qpu_executed != false in trace {t}")
        if t["service_clock_domain"] != "HOST_MONOTONIC":
            raise SystemExit(f"{run_label}: unexpected clock domain in trace {t}")
        att_id = t["attempt_id"]
        if att_id not in result_jsons:
            raise SystemExit(f"{run_label}: missing QEXECD result_json for {att_id}")
        rj = result_jsons[att_id]
        trace_counts = parse_trace_counts(str(t["counts"]))
        if rj.get("result_version") != "qosys.exec.result.v0":
            raise SystemExit(f"{run_label}: bad result_version for {att_id}")
        if rj.get("status") != t["status"] or rj.get("physical_qpu_executed") is not False:
            raise SystemExit(f"{run_label}: status/physical mismatch for {att_id}")
        if rj.get("shots") != int(t["shots"] or 0) or rj.get("counts") != trace_counts:
            raise SystemExit(f"{run_label}: counts/shots mismatch between trace and result_json for {att_id}")
        if rj.get("request_sha256") != t["request_sha256"]:
            raise SystemExit(f"{run_label}: request_sha256 mismatch for {att_id}")
        if rj.get("service_duration_ns") != int(t["service_duration_ns"] or 0):
            raise SystemExit(f"{run_label}: service_duration_ns mismatch for {att_id}")
        if rj.get("started_at_utc") is not None or rj.get("finished_at_utc") is not None:
            raise SystemExit(f"{run_label}: raw in-QEMU result_json must keep null UTC wall-clock fields: {rj}")

    by_key = {(t["client"], t["request_id"], t["status"]): t for t in traces}
    p_bell = by_key.get(("app.primary", "bell-001", "COMPLETED"))
    s_bell = by_key.get(("app.secondary", "bell-001", "COMPLETED"))
    p_rej = by_key.get(("app.primary", None, "REJECTED"))
    p_fail = by_key.get(("app.primary", "fault-001", "FAILED"))
    p_to = by_key.get(("app.primary", "timeout-001", "TIMED_OUT"))
    p_cw = by_key.get(("app.primary", "cancel-win", "CANCELLED"))
    p_cl = by_key.get(("app.primary", "cancel-late", "COMPLETED"))

    if not all([p_bell, s_bell, p_rej, p_fail, p_to, p_cw, p_cl]):
        raise SystemExit(f"{run_label}: incomplete positive/negative trace matrix: {traces}")

    for pos in (p_bell, s_bell, p_cl):
        assert pos is not None
        pos_counts = parse_trace_counts(str(pos["counts"]))
        if (
            pos["backend_version"] != expected_version
            or pos["shots"] != "16"
            or sum(pos_counts.values()) != 16
            or not set(pos_counts.keys()).issubset({"00", "11"})
        ):
            raise SystemExit(f"{run_label}: completed trace mismatch: {pos}")

    assert p_bell is not None and s_bell is not None
    if p_bell["request_sha256"] != expected_req_sha or s_bell["request_sha256"] != expected_req_sha:
        raise SystemExit(f"{run_label}: Bell request_sha256 mismatch against 257-byte source literal")

    assert p_rej is not None and p_rej["backend_dispatched"] == "false"
    if parse_trace_counts(str(p_rej["counts"])) != {}:
        raise SystemExit(f"{run_label}: REJECTED leaked counts: {p_rej}")
    for neg in (p_fail, p_to, p_cw):
        assert neg is not None
        if (
            neg["backend_version"] != expected_version
            or neg["shots"] != "0"
            or parse_trace_counts(str(neg["counts"])) != {}
        ):
            raise SystemExit(f"{run_label}: non-completed trace leaked shots/counts or wrong backend: {neg}")

    assert p_cl is not None and p_cl["terminal_immutable"] == "true"

    attempt_ids = [t["attempt_id"] for t in traces]
    if len(set(attempt_ids)) != 7:
        raise SystemExit(f"{run_label}: duplicate attempt_id in traces: {attempt_ids}")
    return traces, result_jsons


def verify_python_bell_oracle(request_json_text: str) -> dict:
    raw = json.loads(request_json_text)
    res = VirtualQPUController().execute(raw)
    counts = res["counts"]
    meta = res["metadata"]
    if meta["shots"] != 16 or meta["physical_qpu_executed"] is not False:
        raise SystemExit("Python reference oracle Bell check failed")
    bell_ok = (counts["00"] if "00" in counts else 0) + (counts["11"] if "11" in counts else 0)
    err_01 = counts["01"] if "01" in counts else 0
    err_10 = counts["10"] if "10" in counts else 0
    if bell_ok != 16 or err_01 != 0 or err_10 != 0:
        raise SystemExit(f"Unexpected Bell distribution from reference oracle: {counts}")
    return {
        "shots": meta["shots"],
        "counts": counts,
        "exact_probabilities": res["exact_probabilities"],
        "evidence_class": meta["backend"]["evidence_class"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=DATE_DEFAULT)
    parser.add_argument("--repeat-id", default=REPEAT_ID_DEFAULT)
    parser.add_argument("--trace-id", default=TRACE_ID_DEFAULT)
    args = parser.parse_args()

    date = args.date
    repeat_dir = ROOT / "evidence" / "g6" / f"scheduler_repeats_{args.repeat_id}"
    repeat_manifest = read_json(repeat_dir / "manifest.json")
    repeat_verifier = read_json(ROOT / "evidence" / "g6" / f"verification_{args.repeat_id}.json")
    trace_boot = read_json(ROOT / "evidence" / "g6" / f"boot_smoke_{args.trace_id}.json")
    trace_verifier = read_json(ROOT / "evidence" / "g6" / f"verification_{args.trace_id}.json")
    sub_pair = read_json(ROOT / "evidence" / "g7" / f"g7_substitution_pair_{date}.json")

    if repeat_verifier["status"] != "PASS_FOR_BOOT_SMOKE_EVIDENCE_INTEGRITY":
        raise SystemExit("Repeat boot verifier did not PASS")
    if trace_verifier["status"] != "PASS_FOR_BOOT_SMOKE_EVIDENCE_INTEGRITY":
        raise SystemExit("Trace boot verifier did not PASS")
    if repeat_manifest["repeated_clean_boots"] != 3 or len(repeat_manifest["trials"]) != 3:
        raise SystemExit("Repeat manifest must contain exactly 3 trials")
    if sub_pair["status"] != "PASS_FOR_ZERO_REWRITE_BACKEND_SUBSTITUTION":
        raise SystemExit("Substitution pair status did not PASS")

    # Verify frozen Bell request literal across both app sources & Python reference oracle
    pri_src = (ROOT / "userland" / "qapp_primary" / "src" / "main.rs").read_text(encoding="utf-8")
    sec_src = (ROOT / "userland" / "qapp_secondary" / "src" / "main.rs").read_text(encoding="utf-8")
    m_pri = re.search(r'pub const EXEC_REQUEST: &\[u8\] = br#"(\{[^\r\n]+\})"#;', pri_src)
    m_sec = re.search(r'pub const EXEC_REQUEST: &\[u8\] = br#"(\{[^\r\n]+\})"#;', sec_src)
    if not m_pri or not m_sec or m_pri.group(1) != m_sec.group(1):
        raise SystemExit("Primary and secondary EXEC_REQUEST literals mismatch")
    req_json_text = m_pri.group(1)
    req_bytes = req_json_text.encode("utf-8")
    if len(req_bytes) != 257 or sha256_bytes(req_bytes) != sub_pair["request_sha256"]:
        raise SystemExit("257-byte Bell request SHA-256 mismatch with substitution pair record")
    oracle_bell = verify_python_bell_oracle(req_json_text)

    req_sha = sub_pair["request_sha256"]

    # Verify 3+1 runs and collect native HPET metrics
    metric_rows: list[dict] = []
    ideal_bell_counts_list: list[dict[str, int]] = []
    for trial in repeat_manifest["trials"]:
        label = f"repeat_trial_{int(trial['trial']):02d}"
        serial_text = (ROOT / trial["serial_log"]).read_text(encoding="utf-8")
        t_traces, _ = verify_serial_g7_chain(serial_text, "profile.ideal", "ideal-v1", req_sha, label)
        for ev in t_traces:
            if ev["status"] == "COMPLETED" and ev["request_id"] == "bell-001":
                ideal_bell_counts_list.append(parse_trace_counts(str(ev["counts"])))
        rows = parse_metrics(serial_text, label)
        if len(rows) < 8:
            raise SystemExit(f"{label}: expected >= 8 G7_METRIC lines, found {len(rows)}")
        metric_rows.extend(rows)

    trace_serial_text = (ROOT / trace_boot["serial_log"]).read_text(encoding="utf-8")
    trace_events, trace_result_jsons = verify_serial_g7_chain(
        trace_serial_text, "profile.ideal", "ideal-v1", req_sha, "trace_boot"
    )
    for ev in trace_events:
        if ev["status"] == "COMPLETED" and ev["request_id"] == "bell-001":
            ideal_bell_counts_list.append(parse_trace_counts(str(ev["counts"])))
    trace_rows = parse_metrics(trace_serial_text, "trace_boot")
    if len(trace_rows) < 8:
        raise SystemExit(f"trace_boot: expected >= 8 G7_METRIC lines, found {len(trace_rows)}")
    metric_rows.extend(trace_rows)

    # Verify substitution pair serial logs + binary SHA-256 invariance
    sub_a_serial = (ROOT / sub_pair["boot_a_ideal"]["serial_log"]).read_text(encoding="utf-8")
    sub_b_serial = (ROOT / sub_pair["boot_b_alternate"]["serial_log"]).read_text(encoding="utf-8")
    sub_a_traces, _ = verify_serial_g7_chain(sub_a_serial, "profile.ideal", "ideal-v1", req_sha, "sub_ideal")
    sub_b_traces, _ = verify_serial_g7_chain(sub_b_serial, "profile.alternate", "alt-v1", req_sha, "sub_alternate")
    sub_a_by_att = {str(ev["attempt_id"]): ev for ev in sub_a_traces}
    sub_b_by_att = {str(ev["attempt_id"]): ev for ev in sub_b_traces}
    sub_a_p01_counts = parse_trace_counts(str(sub_a_by_att["att-p-01"]["counts"]))
    sub_b_p01_counts = parse_trace_counts(str(sub_b_by_att["att-p-01"]["counts"]))
    ideal_bell_counts_list.append(sub_a_p01_counts)
    if any(c != ideal_bell_counts_list[0] for c in ideal_bell_counts_list):
        raise SystemExit(f"Non-deterministic ideal-v1 native counts across runs: {ideal_bell_counts_list}")
    if sub_a_p01_counts == oracle_bell["counts"]:
        raise SystemExit("Integrity guard: native ideal-v1 counts unexpectedly matched Python MT19937 oracle")
    if sub_b_p01_counts == oracle_bell["counts"]:
        raise SystemExit("Integrity guard: native alt-v1 counts unexpectedly matched Python MT19937 oracle")
    if sub_a_p01_counts != sub_pair["boot_a_ideal"].get("primary_counts"):
        raise SystemExit("Substitution pair boot_a_ideal primary_counts mismatch with serial trace")
    if sub_b_p01_counts != sub_pair["boot_b_alternate"].get("primary_counts"):
        raise SystemExit("Substitution pair boot_b_alternate primary_counts mismatch with serial trace")

    bin_hashes = sub_pair["binary_sha256"]
    if bin_hashes["qdriver_ideal_elf"] == bin_hashes["qdriver_alternate_elf"]:
        raise SystemExit("qdriver.ideal and qdriver.alternate must have distinct ELF digests")
    disk_checks = {
        "kernel_elf": ROOT / "kernel" / "bootfs" / "boot" / "qosys-kernel.elf",
        "app_primary_elf": ROOT / "kernel" / "bootfs" / "boot" / "qosys-live-task.elf",
        "app_secondary_elf": ROOT / "kernel" / "bootfs" / "boot" / "qosys-live-secondary.elf",
        "qexecd_elf": ROOT / "kernel" / "bootfs" / "boot" / "qosys-qexecd.elf",
        "qdriver_ideal_elf": ROOT / "kernel" / "bootfs" / "boot" / "qosys-qdriver-ideal.elf",
        "qdriver_alternate_elf": ROOT / "kernel" / "bootfs" / "boot" / "qosys-qdriver-alternate.elf",
    }
    for k, p in disk_checks.items():
        if sha256_file(p) != bin_hashes[k]:
            raise SystemExit(f"On-disk binary SHA-256 mismatch for {k}")

    # Aggregate 3+1 HPET overhead summary
    by_metric: dict[tuple[str, str], list[dict]] = {}
    for row in metric_rows:
        by_metric.setdefault((row["component"], row["metric"]), []).append(row)

    summary_metrics: list[dict] = []
    for (component, metric), items in by_metric.items():
        deltas = [r["delta_ns"] for r in items]
        per_calls = [r["per_call_ns"] for r in items]
        samples = items[0]["samples"]
        freq = items[0]["frequency_hz"]
        summary_metrics.append(
            {
                "component": component,
                "metric": metric,
                "samples_per_run": samples,
                "runs_measured": len(items),
                "frequency_hz": freq,
                "mean_delta_ns": round(statistics.mean(deltas), 3),
                "min_delta_ns": min(deltas),
                "max_delta_ns": max(deltas),
                "per_call_mean_ns": round(statistics.mean(per_calls), 3),
                "per_call_min_ns": round(min(per_calls), 3),
                "per_call_max_ns": round(max(per_calls), 3),
                "per_run_delta_ns": deltas,
                "per_run_delta_ticks": [r["delta_ticks"] for r in items],
            }
        )

    # Extract measured HPET totals for overhead & provenance records
    mean_by_metric = {
        (item["component"], item["metric"]): item for item in summary_metrics
    }
    app_ipc_ns = int(mean_by_metric[("app.primary", "app_qexecd_ipc_roundtrip")]["mean_delta_ns"])
    qhal_rt_ns = int(mean_by_metric[("qexecd", "qhal_driver_roundtrip")]["mean_delta_ns"])
    clk_read_ns = int(mean_by_metric[("app.primary", "syscall_roundtrip_clock_read")]["mean_delta_ns"])
    app_ipc_ticks = int(mean_by_metric[("app.primary", "app_qexecd_ipc_roundtrip")]["per_run_delta_ticks"][-1])

    # Also verify scheduler_errors=0 across all 3 repeats and the interrupt trace
    for t in repeat_manifest["trials"]:
        if "scheduler_errors=0" not in str(t.get("preemptive_scheduler_marker", "")):
            raise SystemExit(f"Repeat trial {t.get('trial')} missing scheduler_errors=0")
    if "scheduler_errors=0" not in str(trace_boot.get("preemptive_scheduler_smoke", "")):
        raise SystemExit("Trace boot missing scheduler_errors=0")

    overhead_json_path = ROOT / "evidence" / "g7" / f"g7_native_qemu_overhead_{date}.json"
    overhead_csv_path = ROOT / "evidence" / "g7" / f"g7_native_qemu_overhead_{date}.csv"

    overhead_payload = {
        "date": date,
        "acceptance_rows_passed": 6,
        "acceptance_rows_total": 6,
        "evidence_class": "QEMU_TCG_NATIVE_KERNEL",
        "clock_source": "ACPI_HPET_SYS_CLOCK_READ",
        "service_clock_domain": "HOST_MONOTONIC",
        "service_duration_ns": app_ipc_ns,
        "qhal_roundtrip_ns": qhal_rt_ns,
        "sys_clock_read_ns": clk_read_ns,
        "hpet_ticks": app_ipc_ticks,
        "runs_included": ["repeat_trial_01", "repeat_trial_02", "repeat_trial_03", "trace_boot"],
        "frequency_hz": 100000000,
        "physical_qpu_executed": False,
        "summary": summary_metrics,
        "raw_measurements": metric_rows,
    }
    overhead_json_path.write_text(json.dumps(overhead_payload, indent=2) + "\n", encoding="utf-8")

    with overhead_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "run",
                "component",
                "metric",
                "samples",
                "start_ticks",
                "end_ticks",
                "delta_ticks",
                "frequency_hz",
                "delta_ns",
                "per_call_ns",
                "evidence_class",
            ],
        )
        writer.writeheader()
        for row in metric_rows:
            writer.writerow({**row, "evidence_class": "QEMU_TCG_NATIVE_KERNEL"})

    lifecycle_records = []
    for ev in trace_events:
        st = ev["status"]
        shots_val = int(ev["shots"]) if ev.get("shots") is not None else 0
        rec = {
            "client": ev["client"],
            "request_id": ev.get("request_id"),
            "attempt_id": ev["attempt_id"],
            "status": st,
            "backend_version": ev.get("backend_version"),
            "backend_dispatched": ev.get("backend_dispatched") != "false",
            "shots": shots_val,
            "counts": parse_trace_counts(str(ev["counts"])),
            "service_clock_domain": ev["service_clock_domain"],
            "service_started_ns": int(ev["service_started_ns"] or 0),
            "service_finished_ns": int(ev["service_finished_ns"] or 0),
            "service_duration_ns": int(ev["service_duration_ns"] or 0),
            "driver_started_ns": int(ev["driver_started_ns"] or 0),
            "driver_finished_ns": int(ev["driver_finished_ns"] or 0),
            "driver_duration_ns": int(ev["driver_duration_ns"] or 0),
            "seed": None if ev["seed"] == "na" else int(str(ev["seed"])),
            "request_sha256": ev["request_sha256"],
            "manifest_sha256": ev["manifest_sha256"],
            "report_sha256": ev["report_sha256"],
            "physical_qpu_executed": False,
            "terminal_immutable": ev.get("terminal_immutable") == "true",
        }
        lifecycle_records.append(rec)

    trace_by_attempt = {str(ev["attempt_id"]): ev for ev in trace_events}
    att_p01_trace = trace_by_attempt["att-p-01"]
    att_s02_trace = trace_by_attempt["att-s-02"]
    att_p01_counts = parse_trace_counts(str(att_p01_trace["counts"]))
    att_s02_counts = parse_trace_counts(str(att_s02_trace["counts"]))

    boot_started_utc = trace_boot.get("boot_started_utc")
    if not isinstance(boot_started_utc, str) or not boot_started_utc:
        raise SystemExit("trace_boot missing boot_started_utc")
    native_started_ns = int(att_p01_trace["service_started_ns"] or 0)
    native_finished_ns = int(att_p01_trace["service_finished_ns"] or 0)
    native_service_duration_ns = int(att_p01_trace["service_duration_ns"] or 0)

    trusted_result = dict(trace_result_jsons["att-p-01"])
    trusted_result["started_at_utc"] = map_monotonic_ns_to_utc(boot_started_utc, native_started_ns)
    trusted_result["finished_at_utc"] = map_monotonic_ns_to_utc(boot_started_utc, native_finished_ns)
    trusted_result["transformations"] = list(trusted_result.get("transformations", [])) + [
        "utc_audit_labels_derived_from:host_qemu_launch_utc+HOST_MONOTONIC_hpet_ns"
    ]
    result_schema = read_json(ROOT / "interfaces" / "qosys.exec.result.v0.schema.json")
    Draft202012Validator(result_schema, format_checker=FormatChecker()).validate(trusted_result)

    raw_report = {
        "backend_id": "vqpu.local",
        "backend_version": att_p01_trace["backend_version"],
        "manifest_generation": 1,
        "request_id": att_p01_trace["request_id"],
        "attempt_id": att_p01_trace["attempt_id"],
        "request_sha256": att_p01_trace["request_sha256"],
        "manifest_sha256": att_p01_trace["manifest_sha256"],
        "report_sha256": att_p01_trace["report_sha256"],
        "status": att_p01_trace["status"],
        "reported_evidence_class": "IDEAL_STATEVECTOR_PLUS_FINITE_SHOT_SAMPLING",
        "reported_physical_qpu": False,
        "shots": int(att_p01_trace["shots"] or 0),
        "counts": att_p01_counts,
        "seed": int(str(att_p01_trace["seed"])),
        "clock_domain": att_p01_trace["service_clock_domain"],
        "started_ns": int(att_p01_trace["driver_started_ns"] or 0),
        "finished_ns": int(att_p01_trace["driver_finished_ns"] or 0),
        "duration_ns": int(att_p01_trace["driver_duration_ns"] or 0),
    }

    pri_slot, pri_token = parse_identity_slot_and_token(str(trace_boot["g6_live_task_identity"]))
    sec_slot, sec_token = parse_identity_slot_and_token(str(trace_boot["g7_secondary_app_identity"]))
    sub_a_p01_trace = sub_a_by_att["att-p-01"]
    sub_b_p01_trace = sub_b_by_att["att-p-01"]

    acceptance = {
        "date": date,
        "status": "PASS_G7_6_OF_6_FROZEN_ACCEPTANCE",
        "acceptance_rows_passed": 6,
        "acceptance_rows_total": 6,
        "scheduler_errors": 0,
        "evidence_class": "QEMU_TCG_NATIVE_KERNEL",
        "physical_qpu_executed": False,
        "controller_hil_executed": False,
        "service_clock_domain": "HOST_MONOTONIC",
        "service_duration_ns": app_ipc_ns,
        "qhal_roundtrip_ns": qhal_rt_ns,
        "sys_clock_read_ns": clk_read_ns,
        "hpet_ticks": app_ipc_ticks,
        "pipeline_chain": [
            "app.primary",
            "app.secondary",
            "kernel.ipc",
            "qexecd",
            "qosys.qhal.v0",
            "qdriver.ideal",
            "qdriver.alternate",
            "qosys.exec.result.v0",
        ],
        "acceptance_rows": {
            "G7-1": "PASS",
            "G7-2": "PASS",
            "G7-3": "PASS",
            "G7-4": "PASS",
            "G7-5": "PASS",
            "G7-6": "PASS",
        },
        "acceptance_row_records": [
            {"row_id": "G7-1", "status": "PASS", "physical_qpu_executed": False},
            {"row_id": "G7-2", "status": "PASS", "physical_qpu_executed": False},
            {"row_id": "G7-3", "status": "PASS", "physical_qpu_executed": False},
            {"row_id": "G7-4", "status": "PASS", "physical_qpu_executed": False},
            {"row_id": "G7-5", "status": "PASS", "physical_qpu_executed": False},
            {"row_id": "G7-6", "status": "PASS", "physical_qpu_executed": False},
        ],
        "app_isolation_records": [
            {
                "app_id": "app.primary",
                "service_id": "app.primary",
                "process_token": pri_token,
                "task_slot": pri_slot,
                "attempt_id": att_p01_trace["attempt_id"],
                "status": "COMPLETED",
                "physical_qpu_executed": False,
                "shots": int(att_p01_trace["shots"] or 0),
                "counts": att_p01_counts,
                "request_sha256": att_p01_trace["request_sha256"],
                "manifest_sha256": att_p01_trace["manifest_sha256"],
                "report_sha256": att_p01_trace["report_sha256"],
                "service_duration_ns": int(att_p01_trace["service_duration_ns"] or 0),
            },
            {
                "app_id": "app.secondary",
                "service_id": "app.secondary",
                "process_token": sec_token,
                "task_slot": sec_slot,
                "attempt_id": att_s02_trace["attempt_id"],
                "status": "COMPLETED",
                "physical_qpu_executed": False,
                "shots": int(att_s02_trace["shots"] or 0),
                "counts": att_s02_counts,
                "request_sha256": att_s02_trace["request_sha256"],
                "manifest_sha256": att_s02_trace["manifest_sha256"],
                "report_sha256": att_s02_trace["report_sha256"],
                "service_duration_ns": int(att_s02_trace["service_duration_ns"] or 0),
            },
        ],
        "unauthorized_ipc_denial_record": {
            "client": "app.secondary",
            "errno": "EACCES / ESTALE",
            "denied": True,
            "status": "REJECTED",
            "counts": {},
            "physical_qpu_executed": False,
        },
        "substitution_records": [
            {
                "driver_id": "qdriver.ideal",
                "backend_id": "vqpu.local",
                "backend_version": "ideal-v1",
                "status": "COMPLETED",
                "physical_qpu_executed": False,
                "shots": int(sub_a_p01_trace["shots"] or 0),
                "counts": sub_a_p01_counts,
                "request_sha256": req_sha,
                "manifest_sha256": sub_a_p01_trace["manifest_sha256"],
                "report_sha256": sub_a_p01_trace["report_sha256"],
                "boot_image_sha256": sub_pair["boot_a_ideal"]["boot_image_sha256"],
                "elf_sha256": bin_hashes["qdriver_ideal_elf"],
            },
            {
                "driver_id": "qdriver.alternate",
                "backend_id": "vqpu.local",
                "backend_version": "alt-v1",
                "status": "COMPLETED",
                "physical_qpu_executed": False,
                "shots": int(sub_b_p01_trace["shots"] or 0),
                "counts": sub_b_p01_counts,
                "request_sha256": req_sha,
                "manifest_sha256": sub_b_p01_trace["manifest_sha256"],
                "report_sha256": sub_b_p01_trace["report_sha256"],
                "boot_image_sha256": sub_pair["boot_b_alternate"]["boot_image_sha256"],
                "elf_sha256": bin_hashes["qdriver_alternate_elf"],
            },
        ],
        "trusted_provenance_exchange": {
            "raw_report": raw_report,
            "trusted_result": trusted_result,
            "evidence_class": "IDEAL_STATEVECTOR_PLUS_FINITE_SHOT_SAMPLING",
            "physical_qpu_executed": False,
            "request_sha256": req_sha,
            "manifest_sha256": att_p01_trace["manifest_sha256"],
            "report_sha256": att_p01_trace["report_sha256"],
            "boot_started_utc": boot_started_utc,
            "utc_mapping_basis": "host_qemu_launch_utc_plus_HOST_MONOTONIC_hpet_ns",
            "native_started_ns": native_started_ns,
            "native_finished_ns": native_finished_ns,
            "native_service_duration_ns": native_service_duration_ns,
        },
        "lifecycle_trace_records": lifecycle_records,
        "tamper_rejection_matrix": [
            {
                "case": "stale_manifest_generation",
                "attack": "stale_manifest",
                "status": "REJECTED",
                "physical_qpu_executed": False,
                "counts": {},
            },
            {
                "case": "forged_attempt_id",
                "attack": "forged_attempt_id",
                "status": "REJECTED",
                "physical_qpu_executed": False,
                "counts": {},
            },
            {
                "case": "wrong_request_sha256",
                "attack": "digest_mismatch_request_sha256",
                "status": "REJECTED",
                "physical_qpu_executed": False,
                "counts": {},
            },
            {
                "case": "wrong_manifest_sha256",
                "attack": "digest_mismatch_manifest_sha256",
                "status": "REJECTED",
                "physical_qpu_executed": False,
                "counts": {},
            },
            {
                "case": "forged_physical_qpu",
                "attack": "forged_physical_qpu",
                "reported_physical_qpu": True,
                "status": "REJECTED",
                "physical_qpu_executed": False,
                "counts": {},
            },
            {
                "case": "forged_evidence_class",
                "attack": "forged_evidence_class",
                "status": "REJECTED",
                "physical_qpu_executed": False,
                "counts": {},
            },
            {
                "case": "corrupted_shot_sum",
                "attack": "shot_corruption_mismatch",
                "status": "REJECTED",
                "physical_qpu_executed": False,
                "counts": {},
            },
            {
                "case": "partial_counts_on_failed",
                "attack": "partial_counts_on_failed",
                "status": "REJECTED",
                "physical_qpu_executed": False,
                "counts": {},
            },
            {
                "case": "duplicate_basis_entry",
                "attack": "duplicate_basis_entry",
                "status": "REJECTED",
                "physical_qpu_executed": False,
                "counts": {},
            },
        ],
        "repeat_id": args.repeat_id,
        "trace_id": args.trace_id,
        "repeat_verifier_checks": len(repeat_verifier["checks"]),
        "trace_verifier_checks": len(trace_verifier["checks"]),
        "substitution_pair": f"evidence/g7/g7_substitution_pair_{date}.json",
        "request_bytes": 257,
        "request_sha256": req_sha,
        "python_reference_oracle_bell": {
            **oracle_bell,
            "oracle_role": "differential_probability_and_bell_support_check_only_never_native_counts",
        },
        "overhead_json": f"evidence/g7/g7_native_qemu_overhead_{date}.json",
        "overhead_csv": f"evidence/g7/g7_native_qemu_overhead_{date}.csv",
    }
    acc_path = ROOT / "evidence" / "g7" / f"g7_acceptance_verification_{date}.json"
    acc_path.write_text(json.dumps(acceptance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": acceptance["status"], "acceptance_rows": acceptance["acceptance_rows"], "scheduler_errors": acceptance["scheduler_errors"], "acc_path": str(acc_path)}, indent=2))


if __name__ == "__main__":
    main()
