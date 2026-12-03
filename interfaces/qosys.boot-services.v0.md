# QOSys boot-service manifest v0

Status: `BOOT_CONFIGURATION_FORMAT_FOR_G7_IMAGE_SELECTION`; it is not an application ABI or a service-launch PASS.

## Purpose and trust boundary

The boot manifest names Limine boot modules and their declared service roles. It is read from the boot VFS before the G7 image-store smoke. It does not grant object capabilities, authenticate an image, select a backend trust policy, or cause a task to be published. Module bytes remain untrusted input to the ELF loader. The current scheduler test resolves manifest entries but keeps their task records `RESERVED`.

## Wire format

The manifest is ASCII text with LF (`0x0A`) line endings and a maximum size of 512 bytes. The first line is the header and the second line is the generation declaration:

```text
QOSYS-BOOT-SERVICES-V0
generation=<positive unsigned decimal u64>
```

Each remaining nonempty line has exactly three `|`-separated fields:

```text
<role>|<service-id>|<module-path>
```

Current allowed roles are `application`, `executive`, and `driver`. Service IDs are 1–32 bytes, begin with a lowercase ASCII letter, and contain only lowercase ASCII letters, digits, `.` or `-`. IDs are case-sensitive and unique within a manifest.

Module paths are 1–127 printable ASCII bytes under `/boot/`; they cannot contain backslashes, empty path components, `.` components, or `..` components. Repeated module paths are permitted: two service instances may intentionally use identical image bytes.

## Bounds and rejection behavior

- At most eight entries are accepted.
- Generation zero, malformed decimal, overflow, invalid role/ID/path, duplicate ID, missing application role, excess entry count, and input over 512 bytes are rejected.
- No partial manifest is returned on failure.
- The parser does not permit CRLF because `\r` is not valid in the header, generation line, ID, or path grammar.

## Current G7 boot fixture

The supplied generation-1 manifest contains exactly two application entries:

| ID | Role | Module path |
|---|---|---|
| `app.primary` | `application` | `/boot/qosys-live-task.elf` |
| `app.secondary` | `application` | `/boot/qosys-live-secondary.elf` |

The current scheduler image-store smoke requires exactly these IDs, role values, generation 1, and two entries. This is fixture policy, not a general service manager. A later manifest revision that includes qexecd, QDrivers, dependencies, digests, capabilities, or launch policy requires a versioned extension and its own parser/admission evidence.
