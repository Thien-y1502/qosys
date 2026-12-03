# QOSys boot service graph v0

Status: `G7_PREIMPLEMENTATION_POLICY_PARSER`; not a frozen application ABI, not an admission PASS, and not evidence that any declared service ran. The frozen `qosys.exec.v0` request and G7 acceptance contract are unchanged.

## Purpose and trust boundary

This bounded boot policy describes the smallest G7 service topology to be admitted by the supervisor. The kernel may parse and validate identities, roles, one-way channel endpoints and backend profile bindings. The supervisor remains responsible for verifying module presence/ELF constraints, creating process roots, issuing generation-scoped SEND/RECEIVE handles, rollback, and lifecycle cleanup. Parsed policy alone grants no capability. Quantum parsing, QHAL logic, QDriver logic, simulation and report validation remain in separate CPL3 service processes.

## Wire format

ASCII, LF-separated, maximum 2048 bytes. The first two lines are:

```text
QOSYS-BOOT-GRAPH-V0
generation=<positive unsigned decimal u64>
```

Records are strict and have no optional fields:

```text
service|<application|executive|driver>|<service-id>|<module-path>|<sha256-lowercase-hex>
channel|<channel-id>|<sender-service-id>|<receiver-service-id>
binding|<profile-id>|<logical-backend-id>|<driver-service-id>
```

Service identifiers and module paths follow the bounded syntax in `qosys.boot-services.v0.md`. Channel direction is explicit: a successful supervisor admission must grant SEND to the sender and RECEIVE to the receiver, scoped to the same endpoint generation. Each request/result direction is a separate channel. A parser acceptance is not authority to access any other process or endpoint.

## Required G7 topology

The initial topology has exactly five service images:

| Service | Role | Purpose |
|---|---|---|
| `app.primary` | application | First independent client |
| `app.secondary` | application | Second independent client |
| `qexecd` | executive | Request validation, QHAL policy and untrusted report validation |
| `qdriver.ideal` | driver | First virtual implementation |
| `qdriver.alternate` | driver | Independently implemented substitutable virtual implementation |

The active boot image carries this graph at `/boot/qosys-boot-graph.v0`; the kernel reads and parses these Limine boot-module bytes. Each path is paired with the lowercase SHA-256 of the exact boot-module bytes. The kernel streams module content through a 4 KiB scratch buffer and rejects missing or digest-mismatched modules. The declared service image paths are `/boot/qosys-live-task.elf`, `/boot/qosys-live-secondary.elf`, `/boot/qosys-qexecd.elf`, `/boot/qosys-qdriver-ideal.elf`, and `/boot/qosys-qdriver-alternate.elf`.

Eight unidirectional channels connect each application to and from qexecd, and qexecd to and from each driver. There are two named bindings for the same logical backend `vqpu.local`: `profile.ideal` selects `qdriver.ideal`; `profile.alternate` selects `qdriver.alternate`. The selected profile is a boot/service binding. Applications and their `qosys.exec.v0` request bytes remain unchanged across the two binding runs.

`qdriver.alternate` intentionally does not promise a noise model or any physical behavior. A future noise model requires the separate versioned noise contract and evidence class. Both driver capability manifests are untrusted claims and must be checked by qexecd against the admitted service identity and policy.

## Parser evidence and limits

The kernel parser uses fixed-size arrays and rejects unknown record types, malformed role/id/path fields, duplicate service/channel IDs, self-channels, unknown/missing topology entries, extra channels, invalid profile bindings, zero/overflow generation and over-limit input. Its boot self-test parses the graph bytes supplied as a Limine module and rejects an app-to-driver shortcut and two profiles that select the same driver.

The three qexecd/QDriver modules currently supplied at those paths are integrity and loader fixtures only; each exits immediately with a role-specific status. They are not working quantum services and do not execute the frozen request path. Digest verification proves only that graph-selected boot bytes match the graph's pins. The kernel does not yet admit any service from this graph, create declared channels, or prove that a request traverses the graph. The separate active image-selection manifest remains v0 and names only the two app fixtures; G7 remains `IN_PROGRESS`, 0/6 end-to-end acceptance rows passed.
