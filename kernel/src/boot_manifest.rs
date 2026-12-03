//! Versioned, bounded boot-time service-image manifest parser.
//!
//! This manifest is kernel boot configuration, not the application-facing
//! `qosys.exec.v0` request format. It only names boot modules and service
//! roles; it does not grant capabilities or claim that a service was launched.

const HEADER: &[u8] = b"QOSYS-BOOT-SERVICES-V0";
const GENERATION_PREFIX: &[u8] = b"generation=";
const MAX_MANIFEST_BYTES: usize = 512;
const MAX_ENTRIES: usize = 8;
const MAX_ID_BYTES: usize = 32;
const MAX_PATH_BYTES: usize = 127;
const MAX_GRAPH_BYTES: usize = 2048;
const MAX_GRAPH_SERVICES: usize = 5;
const MAX_GRAPH_CHANNELS: usize = 8;
const MAX_GRAPH_BINDINGS: usize = 2;
const GRAPH_HEADER: &[u8] = b"QOSYS-BOOT-GRAPH-V0";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServiceRole {
    Application,
    Executive,
    Driver,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServiceImage<'a> {
    pub role: ServiceRole,
    pub id: &'a [u8],
    pub module_path: &'a [u8],
    pub module_sha256: [u8; 32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ManifestError {
    InvalidHeader,
    InvalidGeneration,
    InvalidEntry,
    InvalidRole,
    InvalidId,
    InvalidPath,
    DuplicateId,
    TooManyEntries,
    TooLarge,
    MissingApplication,
}

pub struct BootServiceManifest<'a> {
    generation: u64,
    entries: [Option<ServiceImage<'a>>; MAX_ENTRIES],
    count: usize,
}

/// A configured, unidirectional IPC capability edge in the G7 service graph.
/// The supervisor will create a SEND handle for `sender` and a RECEIVE handle
/// for `receiver`; parsing this declaration alone does not grant either one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServiceChannel<'a> {
    pub id: &'a [u8],
    pub sender: &'a [u8],
    pub receiver: &'a [u8],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackendBinding<'a> {
    pub profile: &'a [u8],
    pub logical_backend: &'a [u8],
    pub driver_id: &'a [u8],
}

/// Strict bounded graph declaration for the frozen G7 topology. This is a
/// boot policy description, not the app-facing qosys.exec.v0 request and not
/// proof that any declared process was loaded or scheduled.
pub struct BootServiceGraph<'a> {
    generation: u64,
    services: [Option<ServiceImage<'a>>; MAX_GRAPH_SERVICES],
    service_count: usize,
    channels: [Option<ServiceChannel<'a>>; MAX_GRAPH_CHANNELS],
    channel_count: usize,
    bindings: [Option<BackendBinding<'a>>; MAX_GRAPH_BINDINGS],
    binding_count: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphError {
    InvalidHeader,
    InvalidGeneration,
    InvalidEntry,
    InvalidRole,
    InvalidId,
    InvalidPath,
    InvalidDigest,
    DuplicateId,
    TooManyServices,
    TooManyChannels,
    TooManyBindings,
    TooLarge,
    MissingService,
    InvalidChannel,
    InvalidBinding,
}

impl<'a> BootServiceGraph<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, GraphError> {
        if bytes.len() > MAX_GRAPH_BYTES {
            return Err(GraphError::TooLarge);
        }
        let mut lines = bytes.split(|byte| *byte == b'\n');
        if lines.next() != Some(GRAPH_HEADER) {
            return Err(GraphError::InvalidHeader);
        }
        let generation_line = lines.next().ok_or(GraphError::InvalidGeneration)?;
        let generation_bytes = generation_line
            .strip_prefix(GENERATION_PREFIX)
            .ok_or(GraphError::InvalidGeneration)?;
        let generation = parse_decimal(generation_bytes).ok_or(GraphError::InvalidGeneration)?;
        if generation == 0 {
            return Err(GraphError::InvalidGeneration);
        }
        let mut graph = Self {
            generation,
            services: [None; MAX_GRAPH_SERVICES],
            service_count: 0,
            channels: [None; MAX_GRAPH_CHANNELS],
            channel_count: 0,
            bindings: [None; MAX_GRAPH_BINDINGS],
            binding_count: 0,
        };
        for line in lines {
            if line.is_empty() {
                continue;
            }
            let mut fields = line.split(|byte| *byte == b'|');
            match fields.next() {
                Some(b"service") => {
                    if graph.service_count == MAX_GRAPH_SERVICES {
                        return Err(GraphError::TooManyServices);
                    }
                    let role = match fields.next() {
                        Some(b"application") => ServiceRole::Application,
                        Some(b"executive") => ServiceRole::Executive,
                        Some(b"driver") => ServiceRole::Driver,
                        Some(_) => return Err(GraphError::InvalidRole),
                        None => return Err(GraphError::InvalidEntry),
                    };
                    let id = fields.next().ok_or(GraphError::InvalidEntry)?;
                    let module_path = fields.next().ok_or(GraphError::InvalidEntry)?;
                    let digest_hex = fields.next().ok_or(GraphError::InvalidEntry)?;
                    if fields.next().is_some() {
                        return Err(GraphError::InvalidEntry);
                    }
                    if !valid_id(id) {
                        return Err(GraphError::InvalidId);
                    }
                    if !valid_module_path(module_path) {
                        return Err(GraphError::InvalidPath);
                    }
                    let module_sha256 =
                        decode_sha256_hex(digest_hex).ok_or(GraphError::InvalidDigest)?;
                    if graph.services[..graph.service_count]
                        .iter()
                        .flatten()
                        .any(|entry| entry.id == id)
                    {
                        return Err(GraphError::DuplicateId);
                    }
                    graph.services[graph.service_count] = Some(ServiceImage {
                        role,
                        id,
                        module_path,
                        module_sha256,
                    });
                    graph.service_count += 1;
                }
                Some(b"channel") => {
                    if graph.channel_count == MAX_GRAPH_CHANNELS {
                        return Err(GraphError::TooManyChannels);
                    }
                    let id = fields.next().ok_or(GraphError::InvalidEntry)?;
                    let sender = fields.next().ok_or(GraphError::InvalidEntry)?;
                    let receiver = fields.next().ok_or(GraphError::InvalidEntry)?;
                    if fields.next().is_some()
                        || !valid_id(id)
                        || !valid_id(sender)
                        || !valid_id(receiver)
                        || sender == receiver
                    {
                        return Err(GraphError::InvalidChannel);
                    }
                    if graph.channels[..graph.channel_count]
                        .iter()
                        .flatten()
                        .any(|channel| channel.id == id)
                    {
                        return Err(GraphError::DuplicateId);
                    }
                    graph.channels[graph.channel_count] = Some(ServiceChannel {
                        id,
                        sender,
                        receiver,
                    });
                    graph.channel_count += 1;
                }
                Some(b"binding") => {
                    if graph.binding_count == MAX_GRAPH_BINDINGS {
                        return Err(GraphError::TooManyBindings);
                    }
                    let profile = fields.next().ok_or(GraphError::InvalidEntry)?;
                    let logical_backend = fields.next().ok_or(GraphError::InvalidEntry)?;
                    let driver_id = fields.next().ok_or(GraphError::InvalidEntry)?;
                    if fields.next().is_some()
                        || !valid_id(profile)
                        || !valid_id(logical_backend)
                        || !valid_id(driver_id)
                    {
                        return Err(GraphError::InvalidBinding);
                    }
                    if graph.bindings[..graph.binding_count]
                        .iter()
                        .flatten()
                        .any(|binding| binding.profile == profile)
                    {
                        return Err(GraphError::InvalidBinding);
                    }
                    graph.bindings[graph.binding_count] = Some(BackendBinding {
                        profile,
                        logical_backend,
                        driver_id,
                    });
                    graph.binding_count += 1;
                }
                _ => return Err(GraphError::InvalidEntry),
            }
        }
        graph.validate_g7_topology()?;
        Ok(graph)
    }

    fn validate_g7_topology(&self) -> Result<(), GraphError> {
        let role = |id: &[u8]| {
            self.services[..self.service_count]
                .iter()
                .flatten()
                .find(|service| service.id == id)
                .map(|service| service.role)
        };
        if self.generation == 0
            || role(b"app.primary") != Some(ServiceRole::Application)
            || role(b"app.secondary") != Some(ServiceRole::Application)
            || role(b"qexecd") != Some(ServiceRole::Executive)
            || role(b"qdriver.ideal") != Some(ServiceRole::Driver)
            || role(b"qdriver.alternate") != Some(ServiceRole::Driver)
            || self.service_count != MAX_GRAPH_SERVICES
            || self.channel_count != MAX_GRAPH_CHANNELS
            || self.binding_count != MAX_GRAPH_BINDINGS
        {
            return Err(GraphError::MissingService);
        }
        let expected_channels: [(&[u8], &[u8], &[u8]); MAX_GRAPH_CHANNELS] = [
            (b"primary-submit", b"app.primary", b"qexecd"),
            (b"primary-result", b"qexecd", b"app.primary"),
            (b"secondary-submit", b"app.secondary", b"qexecd"),
            (b"secondary-result", b"qexecd", b"app.secondary"),
            (b"ideal-submit", b"qexecd", b"qdriver.ideal"),
            (b"ideal-result", b"qdriver.ideal", b"qexecd"),
            (b"alternate-submit", b"qexecd", b"qdriver.alternate"),
            (b"alternate-result", b"qdriver.alternate", b"qexecd"),
        ];
        for (id, sender, receiver) in expected_channels {
            if !self.channels[..self.channel_count]
                .iter()
                .flatten()
                .any(|channel| {
                    channel.id == id && channel.sender == sender && channel.receiver == receiver
                })
            {
                return Err(GraphError::InvalidChannel);
            }
        }
        let expected_bindings: [(&[u8], &[u8], &[u8]); MAX_GRAPH_BINDINGS] = [
            (b"profile.ideal", b"vqpu.local", b"qdriver.ideal"),
            (b"profile.alternate", b"vqpu.local", b"qdriver.alternate"),
        ];
        for (profile, backend, driver) in expected_bindings {
            if !self.bindings[..self.binding_count]
                .iter()
                .flatten()
                .any(|binding| {
                    binding.profile == profile
                        && binding.logical_backend == backend
                        && binding.driver_id == driver
                })
            {
                return Err(GraphError::InvalidBinding);
            }
        }
        Ok(())
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn services(&self) -> impl Iterator<Item = ServiceImage<'a>> + '_ {
        self.services[..self.service_count]
            .iter()
            .flatten()
            .copied()
    }

    /// Resolve one service identity without weakening its declared role.
    pub fn service_with_role(
        &self,
        id: &[u8],
        required_role: ServiceRole,
    ) -> Option<ServiceImage<'a>> {
        self.services()
            .find(|service| service.id == id && service.role == required_role)
    }

    pub fn channels(&self) -> impl Iterator<Item = ServiceChannel<'a>> + '_ {
        self.channels[..self.channel_count]
            .iter()
            .flatten()
            .copied()
    }

    pub fn bindings(&self) -> impl Iterator<Item = BackendBinding<'a>> + '_ {
        self.bindings[..self.binding_count]
            .iter()
            .flatten()
            .copied()
    }
}

impl<'a> BootServiceManifest<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, ManifestError> {
        if bytes.len() > MAX_MANIFEST_BYTES {
            return Err(ManifestError::TooLarge);
        }
        let mut lines = bytes.split(|byte| *byte == b'\n');
        if lines.next() != Some(HEADER) {
            return Err(ManifestError::InvalidHeader);
        }
        let generation_line = lines.next().ok_or(ManifestError::InvalidGeneration)?;
        let generation_bytes = generation_line
            .strip_prefix(GENERATION_PREFIX)
            .ok_or(ManifestError::InvalidGeneration)?;
        let generation = parse_decimal(generation_bytes).ok_or(ManifestError::InvalidGeneration)?;
        if generation == 0 {
            return Err(ManifestError::InvalidGeneration);
        }

        let mut manifest = Self {
            generation,
            entries: [None; MAX_ENTRIES],
            count: 0,
        };
        for line in lines {
            if line.is_empty() {
                continue;
            }
            if manifest.count == MAX_ENTRIES {
                return Err(ManifestError::TooManyEntries);
            }
            let mut fields = line.split(|byte| *byte == b'|');
            let role = match fields.next() {
                Some(b"application") => ServiceRole::Application,
                Some(b"executive") => ServiceRole::Executive,
                Some(b"driver") => ServiceRole::Driver,
                Some(_) => return Err(ManifestError::InvalidRole),
                None => return Err(ManifestError::InvalidEntry),
            };
            let id = fields.next().ok_or(ManifestError::InvalidEntry)?;
            let module_path = fields.next().ok_or(ManifestError::InvalidEntry)?;
            if fields.next().is_some() {
                return Err(ManifestError::InvalidEntry);
            }
            if !valid_id(id) {
                return Err(ManifestError::InvalidId);
            }
            if !valid_module_path(module_path) {
                return Err(ManifestError::InvalidPath);
            }
            if manifest.entries[..manifest.count]
                .iter()
                .flatten()
                .any(|entry| entry.id == id)
            {
                return Err(ManifestError::DuplicateId);
            }
            manifest.entries[manifest.count] = Some(ServiceImage {
                role,
                id,
                module_path,
                module_sha256: [0; 32],
            });
            manifest.count += 1;
        }
        if manifest.count == 0
            || !manifest.entries[..manifest.count]
                .iter()
                .flatten()
                .any(|entry| entry.role == ServiceRole::Application)
        {
            return Err(ManifestError::MissingApplication);
        }
        Ok(manifest)
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn entries(&self) -> impl Iterator<Item = ServiceImage<'a>> + '_ {
        self.entries[..self.count].iter().flatten().copied()
    }

    pub fn find(&self, id: &[u8]) -> Option<ServiceImage<'a>> {
        self.entries().find(|entry| entry.id == id)
    }
}

fn parse_decimal(bytes: &[u8]) -> Option<u64> {
    if bytes.is_empty() || bytes.iter().any(|byte| !byte.is_ascii_digit()) {
        return None;
    }
    bytes.iter().try_fold(0u64, |value, digit| {
        value.checked_mul(10)?.checked_add(u64::from(*digit - b'0'))
    })
}

fn decode_sha256_hex(bytes: &[u8]) -> Option<[u8; 32]> {
    if bytes.len() != 64 {
        return None;
    }
    let mut digest = [0u8; 32];
    for (index, pair) in bytes.chunks_exact(2).enumerate() {
        let high = hex_nibble(pair[0])?;
        let low = hex_nibble(pair[1])?;
        digest[index] = (high << 4) | low;
    }
    Some(digest)
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        _ => None,
    }
}

fn valid_id(id: &[u8]) -> bool {
    !id.is_empty()
        && id.len() <= MAX_ID_BYTES
        && id[0].is_ascii_lowercase()
        && id.iter().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || *byte == b'.' || *byte == b'-'
        })
}

fn valid_module_path(path: &[u8]) -> bool {
    if path.len() <= b"/boot/".len()
        || path.len() > MAX_PATH_BYTES
        || !path.starts_with(b"/boot/")
        || !path
            .iter()
            .all(|byte| byte.is_ascii_graphic() && *byte != b'\\')
    {
        return false;
    }
    !path[1..]
        .split(|byte| *byte == b'/')
        .any(|component| component.is_empty() || component == b"." || component == b"..")
}

pub fn self_test() -> Result<(), ManifestError> {
    let valid = b"QOSYS-BOOT-SERVICES-V0\ngeneration=7\napplication|app.primary|/boot/app.elf\nexecutive|qexecd|/boot/qexecd.elf\ndriver|vqpu.ideal|/boot/vqpu.elf\n";
    let manifest = BootServiceManifest::parse(valid)?;
    if manifest.generation() != 7
        || manifest.entries().count() != 3
        || manifest.find(b"app.primary").map(|entry| entry.role) != Some(ServiceRole::Application)
        || manifest.find(b"missing").is_some()
    {
        return Err(ManifestError::InvalidEntry);
    }
    let duplicate = b"QOSYS-BOOT-SERVICES-V0\ngeneration=1\napplication|same|/boot/a.elf\ndriver|same|/boot/b.elf\n";
    if !matches!(
        BootServiceManifest::parse(duplicate),
        Err(ManifestError::DuplicateId)
    ) {
        return Err(ManifestError::DuplicateId);
    }
    let traversal = b"QOSYS-BOOT-SERVICES-V0\ngeneration=1\napplication|app|/boot/../outside.elf\n";
    if !matches!(
        BootServiceManifest::parse(traversal),
        Err(ManifestError::InvalidPath)
    ) {
        return Err(ManifestError::InvalidPath);
    }
    let overflow =
        b"QOSYS-BOOT-SERVICES-V0\ngeneration=18446744073709551616\napplication|app|/boot/app.elf\n";
    if !matches!(
        BootServiceManifest::parse(overflow),
        Err(ManifestError::InvalidGeneration)
    ) {
        return Err(ManifestError::InvalidGeneration);
    }
    let too_large = [b' '; MAX_MANIFEST_BYTES + 1];
    if !matches!(
        BootServiceManifest::parse(&too_large),
        Err(ManifestError::TooLarge)
    ) {
        return Err(ManifestError::TooLarge);
    }
    let too_many = b"QOSYS-BOOT-SERVICES-V0\ngeneration=1\napplication|app|/boot/app.elf\ndriver|d1|/boot/d1.elf\ndriver|d2|/boot/d2.elf\ndriver|d3|/boot/d3.elf\ndriver|d4|/boot/d4.elf\ndriver|d5|/boot/d5.elf\ndriver|d6|/boot/d6.elf\ndriver|d7|/boot/d7.elf\ndriver|d8|/boot/d8.elf\n";
    if !matches!(
        BootServiceManifest::parse(too_many),
        Err(ManifestError::TooManyEntries)
    ) {
        return Err(ManifestError::TooManyEntries);
    }
    Ok(())
}

pub fn graph_policy_self_test(valid: &[u8]) -> Result<(), GraphError> {
    let graph = BootServiceGraph::parse(valid)?;
    if graph.generation() != 1
        || graph.services().count() != MAX_GRAPH_SERVICES
        || graph.channels().count() != MAX_GRAPH_CHANNELS
        || graph.bindings().count() != MAX_GRAPH_BINDINGS
        || graph
            .service_with_role(b"app.primary", ServiceRole::Application)
            .is_none()
        || graph
            .service_with_role(b"qexecd", ServiceRole::Executive)
            .is_none()
        || graph
            .service_with_role(b"qdriver.ideal", ServiceRole::Driver)
            .is_none()
        || graph
            .service_with_role(b"qexecd", ServiceRole::Application)
            .is_some()
        || graph
            .service_with_role(b"qdriver.ideal", ServiceRole::Executive)
            .is_some()
    {
        return Err(GraphError::InvalidEntry);
    }
    let mut altered = [0u8; MAX_GRAPH_BYTES];
    let altered_len = replace_graph_bytes(
        valid,
        b"channel|primary-submit|app.primary|qexecd",
        b"channel|primary-submit|app.primary|qdriver.ideal",
        &mut altered,
    )?;
    if !matches!(
        BootServiceGraph::parse(&altered[..altered_len]),
        Err(GraphError::InvalidChannel)
    ) {
        return Err(GraphError::InvalidChannel);
    }
    let altered_len = replace_graph_bytes(
        valid,
        b"binding|profile.alternate|vqpu.local|qdriver.alternate",
        b"binding|profile.noise|vqpu.local|qdriver.ideal",
        &mut altered,
    )?;
    if !matches!(
        BootServiceGraph::parse(&altered[..altered_len]),
        Err(GraphError::InvalidBinding)
    ) {
        return Err(GraphError::InvalidBinding);
    }
    let first_service = valid
        .split(|byte| *byte == b'\n')
        .find(|line| line.starts_with(b"service|"))
        .ok_or(GraphError::InvalidEntry)?;
    let digest_field = first_service
        .rsplit(|byte| *byte == b'|')
        .next()
        .ok_or(GraphError::InvalidDigest)?;
    let altered_len = replace_graph_bytes(valid, digest_field, b"not-a-sha256", &mut altered)?;
    if !matches!(
        BootServiceGraph::parse(&altered[..altered_len]),
        Err(GraphError::InvalidDigest)
    ) {
        return Err(GraphError::InvalidDigest);
    }
    Ok(())
}

fn replace_graph_bytes(
    bytes: &[u8],
    needle: &[u8],
    replacement: &[u8],
    output: &mut [u8; MAX_GRAPH_BYTES],
) -> Result<usize, GraphError> {
    let start = bytes
        .windows(needle.len())
        .position(|window| window == needle)
        .ok_or(GraphError::InvalidEntry)?;
    let length = start
        .checked_add(replacement.len())
        .and_then(|prefix| prefix.checked_add(bytes.len() - start - needle.len()))
        .ok_or(GraphError::TooLarge)?;
    if length > output.len() {
        return Err(GraphError::TooLarge);
    }
    output[..start].copy_from_slice(&bytes[..start]);
    output[start..start + replacement.len()].copy_from_slice(replacement);
    let suffix_start = start + needle.len();
    output[start + replacement.len()..length].copy_from_slice(&bytes[suffix_start..]);
    Ok(length)
}
