# Contributing to QOSys

Thank you for your interest in contributing to **QOSys** (Apache-2.0)!

## Engineering Guidelines
1. **Zero-Bypass Invariant:** Applications and plugins must submit quantum jobs exclusively through the executive and QHAL boundary.
2. **Evidence-Class Separation:** Simulators and emulators must never emit `physical_qpu_executed=true`.
3. **No Secrets or Personal Paths:** Never commit `.env` files, API keys, SDK secrets, or absolute workstation paths.

## Local Verification
```bash
pytest tests/ -q
cd userland && cargo test
```
