# Security Policy & Zero-Trust Threat Model

QOSys treats user-mode quantum hardware drivers (`QHAL`) and remote cloud responses as untrusted outside the kernel and `qexecd` trust anchor. Never store QPU credentials inside this repository; load runtime credentials exclusively from environment variables or outside-repository secret files.

To report a security issue, open a private GitHub Security Advisory or contact the maintainer via `https://albuspotter.vercel.app/en`.
