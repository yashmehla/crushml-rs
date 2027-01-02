//! Optional Hugging Face Hub model resolution and caching (`hf://org/repo`).
//!
//! When compiled without the `hf` feature, local paths pass through untouched and
//! `hf://` URIs return an actionable error pointing users to `--features hf` or
//! manual download. When compiled with `--features hf`, validated public
//! repositories are downloaded from `https://huggingface.co/{org}/{repo}/resolve/main/model.safetensors`
//! into a collision-safe, user-owned local cache directory using streaming HTTPS I/O,
//! structural `.safetensors` validation, and no-clobber hard-link publication.

#[cfg(any(feature = "hf", test))]
use std::ffi::OsStr;
use std::path::{Path, PathBuf};

const HF_SCHEME_LOWER: &str = "hf://";
#[cfg(any(feature = "hf", test))]
const MAX_REPO_SEGMENT_LEN: usize = 96;

#[cfg(feature = "hf")]
const HF_HOST: &str = "huggingface.co";
#[cfg(feature = "hf")]
const HF_REVISION: &str = "main";
#[cfg(feature = "hf")]
const HF_MODEL_FILENAME: &str = "model.safetensors";
#[cfg(feature = "hf")]
const CACHE_NAMESPACE: &str = "crushml";
#[cfg(feature = "hf")]
const HF_CACHE_SUBDIR: &str = "hf";

#[cfg(feature = "hf")]
const MAX_REDIRECTS: usize = 5;
#[cfg(feature = "hf")]
const CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15);
#[cfg(feature = "hf")]
const READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);
#[cfg(feature = "hf")]
const WRITE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15);
#[cfg(feature = "hf")]
const STREAM_BUF_LEN: usize = 64 * 1024;
/// Official SafeTensors specification maximum JSON header size (100 MB).
#[cfg(feature = "hf")]
const MAX_SAFETENSORS_HEADER_SIZE: u64 = 100_000_000;
#[cfg(all(feature = "hf", windows))]
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

/// Actionable error emitted when `hf://` is used without `--features hf`.
pub const HF_FEATURE_DISABLED_ERROR: &str =
    "Hugging Face model downloads (`hf://...`) require the optional `hf` feature.\n\
Rebuild from source with `cargo build --features hf` (or `cargo install crushml --features hf`), \
or download `model.safetensors` manually and pass its local path.";

/// Validated public Hugging Face repository reference (`hf://<org>/<repo>`).
#[cfg(any(feature = "hf", test))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HfRepo {
    org: String,
    repo: String,
}

#[cfg(any(feature = "hf", test))]
impl HfRepo {
    /// Parse and strictly validate an `hf://<org>/<repo>` URI.
    pub(crate) fn parse(uri: &str) -> Result<Self, String> {
        let rest = uri.strip_prefix(HF_SCHEME_LOWER).ok_or_else(|| {
            "Invalid Hugging Face URI: expected exact lowercase `hf://<org>/<repo>` scheme"
                .to_string()
        })?;

        if rest.is_empty() {
            return Err("Invalid Hugging Face URI: missing `<org>/<repo>`".to_string());
        }

        for ch in rest.chars() {
            if !ch.is_ascii()
                || ch.is_ascii_control()
                || ch.is_ascii_whitespace()
                || matches!(ch, '\\' | '?' | '#' | '%' | '@' | ':' | ';')
            {
                return Err(format!(
                    "Invalid Hugging Face URI: disallowed character or delimiter in `{uri}`"
                ));
            }
        }

        let mut parts = rest.split('/');
        let org = parts.next().unwrap_or_default();
        let repo = parts.next().ok_or_else(|| {
            "Invalid Hugging Face URI: expected `hf://<org>/<repo>` with both organization and repository"
                .to_string()
        })?;
        if parts.next().is_some() {
            return Err(
                "Invalid Hugging Face URI: expected exactly `hf://<org>/<repo>` with no extra path segments or trailing slash"
                    .to_string(),
            );
        }

        validate_segment(org, "organization")?;
        validate_segment(repo, "repository")?;

        Ok(Self {
            org: org.to_string(),
            repo: repo.to_string(),
        })
    }

    #[cfg(feature = "hf")]
    pub(crate) fn download_url(&self) -> String {
        format!(
            "https://{HF_HOST}/{}/{}/resolve/{HF_REVISION}/{HF_MODEL_FILENAME}",
            self.org, self.repo
        )
    }

    #[cfg(feature = "hf")]
    pub(crate) fn org(&self) -> &str {
        &self.org
    }

    #[cfg(feature = "hf")]
    pub(crate) fn repo(&self) -> &str {
        &self.repo
    }
}

#[cfg(any(feature = "hf", test))]
fn validate_segment(segment: &str, label: &str) -> Result<(), String> {
    if segment.is_empty() {
        return Err(format!("Invalid Hugging Face URI: empty {label} segment"));
    }
    if segment.len() > MAX_REPO_SEGMENT_LEN {
        return Err(format!(
            "Invalid Hugging Face URI: {label} segment exceeds {MAX_REPO_SEGMENT_LEN} characters"
        ));
    }
    if segment == "." || segment == ".." {
        return Err(format!(
            "Invalid Hugging Face URI: {label} segment cannot be `.` or `..`"
        ));
    }
    if segment.contains("..") || segment.contains("--") {
        return Err(format!(
            "Invalid Hugging Face URI: {label} segment cannot contain `..` or `--`"
        ));
    }
    if segment.starts_with('-')
        || segment.ends_with('-')
        || segment.starts_with('.')
        || segment.ends_with('.')
    {
        return Err(format!(
            "Invalid Hugging Face URI: {label} segment cannot start or end with `-` or `.`"
        ));
    }
    let lower = segment.to_ascii_lowercase();
    if lower.ends_with(".git") || lower.ends_with(".ipynb") {
        return Err(format!(
            "Invalid Hugging Face URI: {label} segment cannot end with `.git` or `.ipynb`"
        ));
    }
    if !segment
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(format!(
            "Invalid Hugging Face URI: {label} segment may only contain ASCII letters, digits, `-`, `_`, and `.`"
        ));
    }
    Ok(())
}

/// Return `true` when `path` is valid UTF-8 and begins with `hf://` (case-insensitive).
///
/// Non-UTF-8 local paths always return `false` without lossy conversion.
pub fn is_hf_uri(path: &Path) -> bool {
    let Some(s) = path.to_str() else {
        return false;
    };
    let bytes = s.as_bytes();
    bytes.len() >= HF_SCHEME_LOWER.len()
        && bytes[..HF_SCHEME_LOWER.len()].eq_ignore_ascii_case(HF_SCHEME_LOWER.as_bytes())
}

/// Resolve a CLI model path, downloading `hf://<org>/<repo>` into the local cache
/// when the `hf` feature is enabled.
///
/// Local paths (including non-UTF-8 paths) are returned unchanged.
pub fn resolve_model_path(path: &Path) -> Result<PathBuf, String> {
    if !is_hf_uri(path) {
        return Ok(path.to_path_buf());
    }

    #[cfg(not(feature = "hf"))]
    {
        Err(HF_FEATURE_DISABLED_ERROR.to_string())
    }

    #[cfg(feature = "hf")]
    {
        let uri = path
            .to_str()
            .ok_or_else(|| "Invalid Hugging Face URI: must be valid UTF-8".to_string())?;
        let repo = HfRepo::parse(uri)?;
        let cache_root = resolve_cache_root()?;
        let fetcher = UreqFetcher::new();
        resolve_and_cache(&cache_root, &repo, &fetcher)
    }
}

/// Encode bytes as lowercase ASCII hexadecimal for collision-free, exact-identity cache paths.
#[cfg(any(feature = "hf", test))]
fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(any(feature = "hf", test))]
fn non_empty_abs_dir(value: Option<&OsStr>) -> Option<PathBuf> {
    let val = value?;
    if val.is_empty() {
        return None;
    }
    let path = PathBuf::from(val);
    if path.is_absolute() {
        Some(path)
    } else {
        None
    }
}

/// Resolve the platform-appropriate user cache root from explicit environment values.
///
/// Only non-empty absolute paths are accepted so missing or invalid variables fail clearly
/// instead of writing to unexpected relative directories.
#[cfg(any(feature = "hf", test))]
fn resolve_cache_root_from_env(
    os: &str,
    xdg_cache_home: Option<&OsStr>,
    local_app_data: Option<&OsStr>,
    home: Option<&OsStr>,
) -> Result<PathBuf, String> {
    match os {
        "windows" => non_empty_abs_dir(local_app_data).ok_or_else(|| {
            "Cannot determine Hugging Face cache directory: LOCALAPPDATA is unset or not an absolute path"
                .to_string()
        }),
        "macos" => non_empty_abs_dir(home)
            .map(|h| h.join("Library").join("Caches"))
            .ok_or_else(|| {
                "Cannot determine Hugging Face cache directory: HOME is unset or not an absolute path"
                    .to_string()
            }),
        _ => {
            if let Some(xdg) = non_empty_abs_dir(xdg_cache_home) {
                return Ok(xdg);
            }
            non_empty_abs_dir(home)
                .map(|h| h.join(".cache"))
                .ok_or_else(|| {
                    "Cannot determine Hugging Face cache directory: neither XDG_CACHE_HOME nor HOME is set to an absolute path"
                        .to_string()
                })
        }
    }
}

#[cfg(feature = "hf")]
fn resolve_cache_root() -> Result<PathBuf, String> {
    resolve_cache_root_from_env(
        std::env::consts::OS,
        std::env::var_os("XDG_CACHE_HOME").as_deref(),
        std::env::var_os("LOCALAPPDATA").as_deref(),
        std::env::var_os("HOME").as_deref(),
    )
}

/// Build the collision-safe cache file path for a validated repository.
///
/// Layout: `<cache_root>/crushml/hf/<hex(org)>/<hex(repo)>/model.safetensors`
#[cfg(all(feature = "hf", test))]
pub(crate) fn model_cache_path(cache_root: &Path, repo: &HfRepo) -> PathBuf {
    cache_root
        .join(CACHE_NAMESPACE)
        .join(HF_CACHE_SUBDIR)
        .join(hex_encode(repo.org().as_bytes()))
        .join(hex_encode(repo.repo().as_bytes()))
        .join(HF_MODEL_FILENAME)
}

#[cfg(feature = "hf")]
fn model_cache_segments(repo: &HfRepo) -> [String; 4] {
    [
        CACHE_NAMESPACE.to_string(),
        HF_CACHE_SUBDIR.to_string(),
        hex_encode(repo.org().as_bytes()),
        hex_encode(repo.repo().as_bytes()),
    ]
}

#[cfg(feature = "hf")]
fn describe_io_error(action: &str, path: &Path, err: &std::io::Error) -> String {
    match err.kind() {
        std::io::ErrorKind::PermissionDenied => {
            format!("Permission denied while {action} {}", path.display())
        }
        std::io::ErrorKind::NotFound => {
            format!("Path not found while {action} {}", path.display())
        }
        _ => format!("Failed while {action} {}: {err}", path.display()),
    }
}

#[cfg(all(feature = "hf", windows))]
fn is_symlink_or_reparse_point(meta: &std::fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;

    meta.file_type().is_symlink() || (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0)
}

#[cfg(all(feature = "hf", not(windows)))]
fn is_symlink_or_reparse_point(meta: &std::fs::Metadata) -> bool {
    meta.file_type().is_symlink()
}

/// Validate a `.safetensors` file with an independent header-size cap before
/// delegating structural parsing to [`crate::safetensors::SafetensorsReader::open`].
#[cfg(feature = "hf")]
fn validate_safetensors_file(path: &Path) -> Result<(), String> {
    use std::io::Read;

    let mut file =
        std::fs::File::open(path).map_err(|e| describe_io_error("opening model file", path, &e))?;
    let file_len = file
        .metadata()
        .map_err(|e| describe_io_error("inspecting model file", path, &e))?
        .len();
    if file_len < 8 {
        return Err("Invalid safetensors file: shorter than 8-byte header length".to_string());
    }
    let mut len_bytes = [0u8; 8];
    file.read_exact(&mut len_bytes)
        .map_err(|e| describe_io_error("reading safetensors header length", path, &e))?;
    let header_len = u64::from_le_bytes(len_bytes);
    if header_len > MAX_SAFETENSORS_HEADER_SIZE {
        return Err(format!(
            "Invalid safetensors file: header length {header_len} bytes exceeds maximum allowed {MAX_SAFETENSORS_HEADER_SIZE} bytes"
        ));
    }
    let header_end = 8u64
        .checked_add(header_len)
        .ok_or_else(|| "Invalid safetensors file: header length overflow".to_string())?;
    if header_end > file_len {
        return Err("Invalid safetensors file: truncated header".to_string());
    }
    drop(file);

    let reader = crate::safetensors::SafetensorsReader::open(path)?;
    drop(reader);
    Ok(())
}

/// Verify existing application-controlled cache subdirectories are real directories
/// (not symlinks, junctions/reparse points, or files) and create any missing components.
///
/// NOTE: Path-based metadata checks reduce risk but do not eliminate all TOCTOU races;
/// the cache root must remain under trusted user control.
#[cfg(feature = "hf")]
fn ensure_cache_dir(cache_root: &Path, repo: &HfRepo) -> Result<PathBuf, String> {
    let root_meta = std::fs::symlink_metadata(cache_root)
        .map_err(|e| describe_io_error("inspecting cache root", cache_root, &e))?;
    if !root_meta.file_type().is_dir() {
        return Err(format!(
            "Cache root {} is not a directory",
            cache_root.display()
        ));
    }

    let mut cur = cache_root.to_path_buf();
    for segment in model_cache_segments(repo) {
        cur.push(segment);
        match std::fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if is_symlink_or_reparse_point(&meta) {
                    return Err(format!(
                        "Refusing to use symlink or reparse point in Hugging Face cache path: {}",
                        cur.display()
                    ));
                }
                if !meta.file_type().is_dir() {
                    return Err(format!(
                        "Expected directory in Hugging Face cache path, found non-directory: {}",
                        cur.display()
                    ));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => match std::fs::create_dir(&cur) {
                Ok(()) => {}
                Err(create_err) if create_err.kind() == std::io::ErrorKind::AlreadyExists => {
                    let meta = std::fs::symlink_metadata(&cur).map_err(|e| {
                        describe_io_error("re-inspecting cache directory", &cur, &e)
                    })?;
                    if is_symlink_or_reparse_point(&meta) || !meta.file_type().is_dir() {
                        return Err(format!(
                            "Refusing to use unexpected entry in Hugging Face cache path: {}",
                            cur.display()
                        ));
                    }
                }
                Err(create_err) => {
                    return Err(describe_io_error(
                        "creating cache directory",
                        &cur,
                        &create_err,
                    ));
                }
            },
            Err(e) => return Err(describe_io_error("inspecting cache directory", &cur, &e)),
        }
    }
    Ok(cur)
}

/// Inspect the final cache file path without following symlinks or reparse points.
///
/// Returns `Ok(Some(path))` for a valid cached `.safetensors` file, `Ok(None)` when
/// absent (`NotFound`), or an actionable error for symlinks/reparse points, non-regular
/// files, permission errors, or corrupted entries. Never deletes or modifies existing entries.
#[cfg(feature = "hf")]
fn inspect_existing_cache(final_path: &Path) -> Result<Option<PathBuf>, String> {
    let meta = match std::fs::symlink_metadata(final_path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(describe_io_error("inspecting cached model", final_path, &e)),
    };

    if is_symlink_or_reparse_point(&meta) {
        return Err(format!(
            "Refusing to read symlink or reparse point at cached model path: {}",
            final_path.display()
        ));
    }
    if !meta.file_type().is_file() {
        return Err(format!(
            "Expected regular file at cached model path, found non-file entry: {}",
            final_path.display()
        ));
    }

    validate_safetensors_file(final_path).map_err(|e| {
        format!(
            "Existing cached model at {} appears invalid or corrupted ({e}). \
Remove this file manually and re-run to download a fresh copy.",
            final_path.display()
        )
    })?;

    Ok(Some(final_path.to_path_buf()))
}

#[cfg(feature = "hf")]
static TEMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Guard that creates a unique temporary file in the destination directory and
/// deletes it on drop unless disarmed after publication.
#[cfg(feature = "hf")]
struct TempFileGuard {
    path: PathBuf,
    cleanup: bool,
}

#[cfg(feature = "hf")]
impl TempFileGuard {
    fn create_in(dir: &Path) -> Result<(Self, std::fs::File), String> {
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();

        for _ in 0..1024 {
            let seq = TEMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let candidate = dir.join(format!(".{HF_MODEL_FILENAME}.tmp.{pid}.{nanos}.{seq}"));
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(file) => {
                    return Ok((
                        Self {
                            path: candidate,
                            cleanup: true,
                        },
                        file,
                    ));
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(describe_io_error(
                        "creating temporary download file",
                        &candidate,
                        &e,
                    ));
                }
            }
        }
        Err(format!(
            "Failed to create unique temporary file in {}",
            dir.display()
        ))
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

#[cfg(feature = "hf")]
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.cleanup {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

#[cfg(feature = "hf")]
enum HttpResponse {
    Ok {
        content_length: Option<u64>,
        reader: Box<dyn std::io::Read>,
    },
    Redirect {
        status: u16,
        location: Option<String>,
    },
}

#[cfg(feature = "hf")]
trait HttpFetcher {
    fn get(&self, url: &str) -> Result<HttpResponse, String>;
}

#[cfg(feature = "hf")]
struct UreqFetcher {
    agent: ureq::Agent,
}

#[cfg(feature = "hf")]
impl UreqFetcher {
    fn new() -> Self {
        let agent = ureq::AgentBuilder::new()
            .https_only(true)
            .redirects(0)
            .timeout_connect(CONNECT_TIMEOUT)
            .timeout_read(READ_TIMEOUT)
            .timeout_write(WRITE_TIMEOUT)
            .user_agent(concat!("crushml/", env!("CARGO_PKG_VERSION")))
            .build();
        Self { agent }
    }
}

#[cfg(feature = "hf")]
fn parse_content_lengths(values: &[&str]) -> Result<Option<u64>, String> {
    let mut parsed: Option<u64> = None;
    for value in values {
        if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
            return Err("Invalid Content-Length header received from server.".to_string());
        }
        let current = value
            .parse::<u64>()
            .map_err(|_| "Invalid Content-Length header received from server.".to_string())?;
        if let Some(previous) = parsed {
            if previous != current {
                return Err("Conflicting Content-Length headers received from server.".to_string());
            }
        } else {
            parsed = Some(current);
        }
    }
    Ok(parsed)
}

#[cfg(feature = "hf")]
fn format_transport_error(kind: ureq::ErrorKind) -> String {
    match kind {
        ureq::ErrorKind::Dns => "DNS lookup failed while connecting to Hugging Face.".to_string(),
        ureq::ErrorKind::ConnectionFailed => {
            "Connection failed while downloading model from Hugging Face.".to_string()
        }
        ureq::ErrorKind::TooManyRedirects => {
            format!(
                "Too many redirects (exceeded limit of {MAX_REDIRECTS}) while downloading model."
            )
        }
        ureq::ErrorKind::InsecureRequestHttpsOnly => {
            "Refusing insecure non-HTTPS request while downloading model.".to_string()
        }
        ureq::ErrorKind::InvalidUrl | ureq::ErrorKind::UnknownScheme => {
            "Invalid URL encountered while downloading model from Hugging Face.".to_string()
        }
        ureq::ErrorKind::BadStatus | ureq::ErrorKind::BadHeader => {
            "Malformed HTTP response received while downloading model from Hugging Face."
                .to_string()
        }
        ureq::ErrorKind::Io => {
            "Network I/O error or timeout while downloading model from Hugging Face.".to_string()
        }
        _ => "Network transport error while downloading model from Hugging Face.".to_string(),
    }
}

#[cfg(feature = "hf")]
fn format_http_status_error(status: u16) -> String {
    match status {
        401 => "HTTP 401 Unauthorized: private or gated Hugging Face repositories are not supported; download `model.safetensors` manually.".to_string(),
        403 => "HTTP 403 Forbidden: access denied (the repository may be gated or restricted); download `model.safetensors` manually.".to_string(),
        404 => "HTTP 404 Not Found: repository or `main/model.safetensors` was not found (private or sharded-only repositories are not supported).".to_string(),
        _ => format!("HTTP {status} while downloading model from Hugging Face."),
    }
}

#[cfg(feature = "hf")]
impl HttpFetcher for UreqFetcher {
    fn get(&self, url: &str) -> Result<HttpResponse, String> {
        match self.agent.get(url).call() {
            Ok(resp) => {
                let status = resp.status();
                match status {
                    200 => {
                        let content_length = parse_content_lengths(&resp.all("content-length"))?;
                        Ok(HttpResponse::Ok {
                            content_length,
                            reader: resp.into_reader(),
                        })
                    }
                    301 | 302 | 303 | 307 | 308 => Ok(HttpResponse::Redirect {
                        status,
                        location: resp.header("location").map(str::to_owned),
                    }),
                    206 => Err(
                        "Server returned HTTP 206 Partial Content instead of a complete file."
                            .to_string(),
                    ),
                    other => Err(format_http_status_error(other)),
                }
            }
            Err(ureq::Error::Status(code, _resp)) => Err(format_http_status_error(code)),
            Err(ureq::Error::Transport(transport)) => Err(format_transport_error(transport.kind())),
        }
    }
}

#[cfg(feature = "hf")]
fn strip_https_scheme(url: &str) -> Option<&str> {
    let bytes = url.as_bytes();
    const PREFIX: &[u8] = b"https://";
    if bytes.len() >= PREFIX.len() && bytes[..PREFIX.len()].eq_ignore_ascii_case(PREFIX) {
        Some(&url[PREFIX.len()..])
    } else {
        None
    }
}

#[cfg(feature = "hf")]
fn has_valid_https_authority(url: &str) -> bool {
    let Some(rest) = strip_https_scheme(url) else {
        return false;
    };
    if rest.contains('\\') {
        return false;
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    !authority.is_empty() && !authority.contains('@')
}

/// Resolve a redirect `Location` against `current_url` while enforcing HTTPS-only hops
/// and never exposing raw URLs or signed query strings in error messages.
#[cfg(feature = "hf")]
fn resolve_redirect_url(current_url: &str, location: &str, status: u16) -> Result<String, String> {
    if location.is_empty()
        || !location.is_ascii()
        || location
            .chars()
            .any(|c| c.is_ascii_control() || c.is_ascii_whitespace() || c == '\\')
    {
        return Err(format!(
            "Invalid redirect Location header received (HTTP {status})."
        ));
    }

    let resolved = if let Some(rest) = location.strip_prefix("//") {
        format!("https://{rest}")
    } else if location.starts_with('/') {
        let Some(after_scheme) = strip_https_scheme(current_url) else {
            return Err(format!(
                "Refusing redirect from non-HTTPS URL (HTTP {status})."
            ));
        };
        let authority = after_scheme
            .split(['/', '?', '#'])
            .next()
            .unwrap_or_default();
        if authority.is_empty() || authority.contains('@') {
            return Err(format!(
                "Invalid redirect base URL encountered (HTTP {status})."
            ));
        }
        format!("https://{authority}{location}")
    } else if let Some(rest) = strip_https_scheme(location) {
        // Normalize ASCII scheme casing (RFC 3986).
        format!("https://{rest}")
    } else if location.contains("://") {
        return Err(format!(
            "Refusing insecure redirect (HTTP {status}): every redirect hop must use HTTPS."
        ));
    } else {
        return Err(format!(
            "Unsupported relative redirect Location header received (HTTP {status})."
        ));
    };

    if !has_valid_https_authority(&resolved) {
        return Err(format!(
            "Invalid HTTPS redirect target received (HTTP {status})."
        ));
    }
    Ok(resolved)
}

#[cfg(feature = "hf")]
fn fetch_following_redirects<F: HttpFetcher>(
    initial_url: &str,
    fetcher: &F,
) -> Result<(Option<u64>, Box<dyn std::io::Read>), String> {
    if !has_valid_https_authority(initial_url) {
        return Err("Initial download URL must use HTTPS.".to_string());
    }

    let mut current_url = initial_url.to_string();
    for hop in 0..=MAX_REDIRECTS {
        match fetcher.get(&current_url)? {
            HttpResponse::Ok {
                content_length,
                reader,
            } => return Ok((content_length, reader)),
            HttpResponse::Redirect { status, location } => {
                if hop == MAX_REDIRECTS {
                    return Err(format!(
                        "Too many redirects (exceeded limit of {MAX_REDIRECTS}) while downloading model from Hugging Face."
                    ));
                }
                let loc = location.ok_or_else(|| {
                    format!("Redirect response (HTTP {status}) missing Location header.")
                })?;
                current_url = resolve_redirect_url(&current_url, &loc, status)?;
            }
        }
    }
    Err(format!(
        "Too many redirects (exceeded limit of {MAX_REDIRECTS}) while downloading model from Hugging Face."
    ))
}

#[cfg(feature = "hf")]
fn resolve_and_cache<F: HttpFetcher>(
    cache_root: &Path,
    repo: &HfRepo,
    fetcher: &F,
) -> Result<PathBuf, String> {
    let dest_dir = ensure_cache_dir(cache_root, repo)?;
    let final_path = dest_dir.join(HF_MODEL_FILENAME);

    if let Some(cached) = inspect_existing_cache(&final_path)? {
        return Ok(cached);
    }

    let (expected_len, mut reader) = fetch_following_redirects(&repo.download_url(), fetcher)?;
    let (temp_guard, file) = TempFileGuard::create_in(&dest_dir)?;
    let mut writer = std::io::BufWriter::with_capacity(STREAM_BUF_LEN, file);
    let mut buf = vec![0u8; STREAM_BUF_LEN];
    let mut bytes_written: u64 = 0;

    loop {
        let n = match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(format!(
                    "Interrupted or failed while streaming model download: {e}"
                ));
            }
        };
        std::io::Write::write_all(&mut writer, &buf[..n])
            .map_err(|e| describe_io_error("writing downloaded model", temp_guard.path(), &e))?;
        bytes_written = bytes_written
            .checked_add(n as u64)
            .ok_or_else(|| "Downloaded file size overflowed u64".to_string())?;
    }

    if let Some(expected) = expected_len {
        if bytes_written != expected {
            return Err(format!(
                "Incomplete model download: received {bytes_written} bytes, expected {expected} bytes from Content-Length."
            ));
        }
    }

    let file = writer.into_inner().map_err(|e| {
        describe_io_error("flushing downloaded model", temp_guard.path(), e.error())
    })?;
    file.sync_data()
        .map_err(|e| describe_io_error("syncing downloaded model", temp_guard.path(), &e))?;
    drop(file);

    // Validate the downloaded file (including header-size cap) before publishing.
    validate_safetensors_file(temp_guard.path())
        .map_err(|e| format!("Downloaded file is not a valid .safetensors model ({e})."))?;

    // Atomically publish via hard link so an existing file (possibly mmap'd) is never overwritten.
    match std::fs::hard_link(temp_guard.path(), &final_path) {
        Ok(()) => {
            // `temp_guard` drop removes the temporary link, leaving `final_path` intact.
            Ok(final_path)
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            match inspect_existing_cache(&final_path)? {
                Some(winner) => Ok(winner),
                None => Err(format!(
                    "Concurrent cache publication ended without a valid file at {}; please retry.",
                    final_path.display()
                )),
            }
        }
        Err(e) => Err(format!(
            "Failed to publish cached model to {} via hard link (note: the cache filesystem must support hard links): {e}",
            final_path.display()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_hf_uris() {
        let valid = [
            ("hf://org/repo", "org", "repo"),
            (
                "hf://sentence-transformers/all-MiniLM-L6-v2",
                "sentence-transformers",
                "all-MiniLM-L6-v2",
            ),
            ("hf://MyOrg/My.Model_1", "MyOrg", "My.Model_1"),
            // Raw Windows reserved names are valid HF identifiers and are hex-encoded in cache paths.
            ("hf://CON/nul", "CON", "nul"),
            ("hf://aux/com1.bin", "aux", "com1.bin"),
        ];
        for (input, expected_org, expected_repo) in valid {
            let parsed = HfRepo::parse(input).unwrap_or_else(|e| panic!("failed on {input}: {e}"));
            assert_eq!(parsed.org, expected_org);
            assert_eq!(parsed.repo, expected_repo);
        }
    }

    #[test]
    fn rejects_invalid_hf_uris() {
        let max_seg = "a".repeat(MAX_REPO_SEGMENT_LEN + 1);
        let too_long = format!("hf://org/{max_seg}");
        let invalid = [
            "",
            "hf://",
            "hf://org",
            "hf://org/",
            "hf:///repo",
            "hf://org/repo/",
            "hf://org/repo/model.safetensors",
            "hf://org/repo/extra/path",
            "hf://./repo",
            "hf://../repo",
            "hf://org/.",
            "hf://org/..",
            "hf://org/foo..bar",
            "hf://org/foo--bar",
            "hf://-org/repo",
            "hf://org-/repo",
            "hf://.org/repo",
            "hf://org./repo",
            "hf://org/-repo",
            "hf://org/repo-",
            "hf://org/.repo",
            "hf://org/repo.",
            "hf://org/repo.git",
            "hf://org/repo.GIT",
            "hf://org/repo.ipynb",
            "hf://org\\repo/name",
            "hf://org/repo\\name",
            "hf://org%2frepo/name",
            "hf://org/repo%2fother",
            "hf://org/repo%2e%2e",
            "hf://org/repo?download=1",
            "hf://org/repo#main",
            "hf://org/repo\nname",
            "hf://org/repo name",
            "hf://user@org/repo",
            "hf://org:80/repo",
            "hf://org;x/repo",
            "hf://org/répo",
            "HF://org/repo",
            "http://huggingface.co/org/repo",
            "https://huggingface.co/org/repo",
            "file:///tmp/model.safetensors",
            too_long.as_str(),
        ];
        for input in invalid {
            assert!(
                HfRepo::parse(input).is_err(),
                "expected invalid URI to be rejected: {input:?}"
            );
        }
    }

    #[test]
    fn detects_hf_prefix_case_insensitively() {
        assert!(is_hf_uri(Path::new("hf://org/repo")));
        assert!(is_hf_uri(Path::new("HF://org/repo")));
        assert!(is_hf_uri(Path::new("Hf://org/repo")));
        assert!(!is_hf_uri(Path::new("model.safetensors")));
        assert!(!is_hf_uri(Path::new("./hf/model.safetensors")));
    }

    #[test]
    fn cache_root_resolution_follows_platform_rules() {
        #[cfg(unix)]
        let abs_root = "/custom/cache";
        #[cfg(unix)]
        let abs_home = "/home/tester";
        #[cfg(windows)]
        let abs_root = r"C:\Custom\Cache";
        #[cfg(windows)]
        let abs_home = r"C:\Users\tester";

        let linux_xdg = resolve_cache_root_from_env(
            "linux",
            Some(OsStr::new(abs_root)),
            None,
            Some(OsStr::new(abs_home)),
        )
        .unwrap();
        assert_eq!(linux_xdg, PathBuf::from(abs_root));

        // Relative or empty XDG_CACHE_HOME falls back to HOME/.cache.
        let linux_fallback = resolve_cache_root_from_env(
            "linux",
            Some(OsStr::new("relative/cache")),
            None,
            Some(OsStr::new(abs_home)),
        )
        .unwrap();
        assert_eq!(linux_fallback, PathBuf::from(abs_home).join(".cache"));

        let macos = resolve_cache_root_from_env(
            "macos",
            Some(OsStr::new(abs_root)),
            None,
            Some(OsStr::new(abs_home)),
        )
        .unwrap();
        assert_eq!(
            macos,
            PathBuf::from(abs_home).join("Library").join("Caches")
        );

        let windows = resolve_cache_root_from_env(
            "windows",
            None,
            Some(OsStr::new(abs_root)),
            Some(OsStr::new(abs_home)),
        )
        .unwrap();
        assert_eq!(windows, PathBuf::from(abs_root));

        assert!(resolve_cache_root_from_env("linux", Some(OsStr::new("")), None, None).is_err());
        assert!(
            resolve_cache_root_from_env("windows", None, Some(OsStr::new("rel")), None).is_err()
        );
        assert!(resolve_cache_root_from_env("macos", None, None, None).is_err());
    }

    #[test]
    fn hex_encoding_preserves_case_distinct_identity() {
        assert_ne!(hex_encode(b"Org"), hex_encode(b"org"));
        assert_ne!(hex_encode(b"MyModel"), hex_encode(b"mymodel"));
        assert_eq!(hex_encode(b"CON"), "434f4e");
        assert_eq!(hex_encode(b"con"), "636f6e");
    }

    #[cfg(feature = "hf")]
    mod hf_enabled {
        use super::*;
        use crate::safetensors::{write_safetensors, TensorData};
        use std::io::{self, Cursor, Read};
        use std::sync::{Arc, Barrier, Mutex};

        struct TempDir(PathBuf);

        impl TempDir {
            fn new(prefix: &str) -> Self {
                let nanos = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos();
                let seq = TEMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let dir = std::env::temp_dir()
                    .join(format!("{prefix}_{}_{nanos}_{seq}", std::process::id()));
                std::fs::create_dir_all(&dir).unwrap();
                Self(dir)
            }

            fn path(&self) -> &Path {
                &self.0
            }
        }

        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        fn make_valid_safetensors_bytes(dir: &Path) -> Vec<u8> {
            let tmp = dir.join("fixture.safetensors");
            let tensor = TensorData::from_f32("w", vec![2, 2], &[1.0, 2.0, 3.0, 4.0]);
            write_safetensors(&tmp, &[tensor], None).unwrap();
            std::fs::read(&tmp).unwrap()
        }

        struct ScriptedFetcher {
            responses: Mutex<Vec<Result<HttpResponse, String>>>,
            seen_urls: Mutex<Vec<String>>,
        }

        impl ScriptedFetcher {
            fn new(responses: Vec<Result<HttpResponse, String>>) -> Self {
                Self {
                    responses: Mutex::new(responses),
                    seen_urls: Mutex::new(Vec::new()),
                }
            }

            fn calls(&self) -> usize {
                self.seen_urls.lock().unwrap().len()
            }
        }

        impl HttpFetcher for ScriptedFetcher {
            fn get(&self, url: &str) -> Result<HttpResponse, String> {
                self.seen_urls.lock().unwrap().push(url.to_string());
                self.responses.lock().unwrap().remove(0)
            }
        }

        struct FailingReader;
        impl Read for FailingReader {
            fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
                Err(io::Error::new(io::ErrorKind::ConnectionReset, "reset"))
            }
        }

        fn list_temp_files(dir: &Path) -> Vec<String> {
            std::fs::read_dir(dir)
                .unwrap()
                .filter_map(|e| e.ok())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| n.contains(".tmp."))
                .collect()
        }

        #[test]
        fn download_url_stays_on_official_host_and_separate_from_cache_path() {
            let repo = HfRepo::parse("hf://MyOrg/MyRepo").unwrap();
            assert_eq!(
                repo.download_url(),
                "https://huggingface.co/MyOrg/MyRepo/resolve/main/model.safetensors"
            );
            let root = Path::new("/cache");
            let path = model_cache_path(root, &repo);
            assert!(path.to_string_lossy().contains(&hex_encode(b"MyOrg")));
            assert!(path.to_string_lossy().contains(&hex_encode(b"MyRepo")));
        }

        #[test]
        fn case_distinct_repos_map_to_distinct_cache_paths() {
            let dir = TempDir::new("crushml_hf_case");
            let bytes = make_valid_safetensors_bytes(dir.path());
            let r_upper = HfRepo::parse("hf://Org/Model").unwrap();
            let r_lower = HfRepo::parse("hf://org/model").unwrap();

            let p_upper = model_cache_path(dir.path(), &r_upper);
            let p_lower = model_cache_path(dir.path(), &r_lower);
            assert_ne!(p_upper, p_lower);

            let f1 = ScriptedFetcher::new(vec![Ok(HttpResponse::Ok {
                content_length: Some(bytes.len() as u64),
                reader: Box::new(Cursor::new(bytes.clone())),
            })]);
            let f2 = ScriptedFetcher::new(vec![Ok(HttpResponse::Ok {
                content_length: Some(bytes.len() as u64),
                reader: Box::new(Cursor::new(bytes)),
            })]);

            let out1 = resolve_and_cache(dir.path(), &r_upper, &f1).unwrap();
            let out2 = resolve_and_cache(dir.path(), &r_lower, &f2).unwrap();
            assert_ne!(out1, out2);
            assert!(out1.is_file());
            assert!(out2.is_file());
        }

        #[test]
        fn cache_hit_skips_downloader() {
            let dir = TempDir::new("crushml_hf_hit");
            let bytes = make_valid_safetensors_bytes(dir.path());
            let repo = HfRepo::parse("hf://acme/demo").unwrap();
            let dest_dir = ensure_cache_dir(dir.path(), &repo).unwrap();
            let final_path = dest_dir.join(HF_MODEL_FILENAME);
            std::fs::write(&final_path, &bytes).unwrap();

            let fetcher = ScriptedFetcher::new(vec![]);
            let resolved = resolve_and_cache(dir.path(), &repo, &fetcher).unwrap();
            assert_eq!(resolved, final_path);
            assert_eq!(fetcher.calls(), 0);
        }

        #[test]
        fn redirects_enforce_https_and_hop_limit_without_leaking_query() {
            let secret_query = "https://cdn.example.invalid/blob?Signature=SUPERSECRET123";
            let fetcher = ScriptedFetcher::new(vec![
                Ok(HttpResponse::Redirect {
                    status: 307,
                    location: Some(secret_query.to_string()),
                }),
                Ok(HttpResponse::Ok {
                    content_length: Some(4),
                    reader: Box::new(Cursor::new(b"test".to_vec())),
                }),
            ]);
            let (len, _) = fetch_following_redirects(
                "https://huggingface.co/org/repo/resolve/main/model.safetensors",
                &fetcher,
            )
            .unwrap();
            assert_eq!(len, Some(4));

            // HTTPS -> HTTP downgrade must fail without echoing the secret query string.
            let downgrade = ScriptedFetcher::new(vec![Ok(HttpResponse::Redirect {
                status: 302,
                location: Some("http://cdn.example.invalid/blob?token=LEAKME".to_string()),
            })]);
            let err = fetch_following_redirects(
                "https://huggingface.co/org/repo/resolve/main/model.safetensors",
                &downgrade,
            )
            .err()
            .unwrap();
            assert!(err.contains("HTTPS"));
            assert!(!err.contains("LEAKME"));

            // Exceeding MAX_REDIRECTS (5 hops) fails.
            let too_many: Vec<_> = (0..=MAX_REDIRECTS)
                .map(|i| {
                    Ok(HttpResponse::Redirect {
                        status: 307,
                        location: Some(format!("https://cdn.example.invalid/hop-{i}?secret=XYZ")),
                    })
                })
                .collect();
            let loop_fetcher = ScriptedFetcher::new(too_many);
            let err = fetch_following_redirects(
                "https://huggingface.co/org/repo/resolve/main/model.safetensors",
                &loop_fetcher,
            )
            .err()
            .unwrap();
            assert!(err.contains("Too many redirects"));
            assert!(!err.contains("XYZ"));

            // Exactly MAX_REDIRECTS (5) hops succeeds.
            let mut exact: Vec<_> = (0..MAX_REDIRECTS)
                .map(|i| {
                    Ok(HttpResponse::Redirect {
                        status: 307,
                        location: Some(format!("https://cdn.example.invalid/hop-{i}")),
                    })
                })
                .collect();
            exact.push(Ok(HttpResponse::Ok {
                content_length: Some(0),
                reader: Box::new(Cursor::new(Vec::new())),
            }));
            let exact_fetcher = ScriptedFetcher::new(exact);
            assert!(fetch_following_redirects(
                "https://huggingface.co/org/repo/resolve/main/model.safetensors",
                &exact_fetcher,
            )
            .is_ok());
        }

        #[test]
        fn content_length_validation_rejects_malformed_and_conflicting_values() {
            assert_eq!(parse_content_lengths(&[]).unwrap(), None);
            assert_eq!(parse_content_lengths(&["42"]).unwrap(), Some(42));
            assert_eq!(parse_content_lengths(&["42", "42"]).unwrap(), Some(42));
            assert!(parse_content_lengths(&["42", "43"]).is_err());
            assert!(parse_content_lengths(&[""]).is_err());
            assert!(parse_content_lengths(&["42abc"]).is_err());
            assert!(parse_content_lengths(&["-1"]).is_err());
            assert!(parse_content_lengths(&[" 10"]).is_err());
        }

        #[test]
        fn redirect_resolution_handles_valid_forms_and_rejects_tricks() {
            let base = "https://huggingface.co/org/repo/resolve/main/model.safetensors";
            assert_eq!(
                resolve_redirect_url(base, "HTTPS://cdn.example.invalid/blob", 307).unwrap(),
                "https://cdn.example.invalid/blob"
            );
            assert_eq!(
                resolve_redirect_url(base, "//cdn.example.invalid/blob", 302).unwrap(),
                "https://cdn.example.invalid/blob"
            );
            assert_eq!(
                resolve_redirect_url(base, "/api/resolve-cache/blob", 307).unwrap(),
                "https://huggingface.co/api/resolve-cache/blob"
            );
            for bad in [
                "HTTP://cdn.example.invalid/blob?token=SECRET",
                "https://user:pass@cdn.example.invalid/blob",
                "https://cdn.example.invalid\\@evil.invalid/blob",
                "relative/path.safetensors",
                "",
            ] {
                let err = resolve_redirect_url(base, bad, 302).unwrap_err();
                assert!(!err.contains("SECRET"), "leaked query in: {err}");
                assert!(!err.contains("pass"), "leaked userinfo in: {err}");
            }
        }

        #[test]
        fn excessive_safetensors_header_length_rejected_without_allocation() {
            let dir = TempDir::new("crushml_hf_huge_hdr");
            let file = dir.path().join("huge_header.safetensors");
            for claimed in [MAX_SAFETENSORS_HEADER_SIZE + 1, u64::MAX] {
                std::fs::write(&file, claimed.to_le_bytes()).unwrap();
                let err = validate_safetensors_file(&file).unwrap_err();
                assert!(
                    err.contains("exceeds maximum allowed"),
                    "expected header cap error for {claimed}, got: {err}"
                );
            }
        }

        #[test]
        fn truncated_interrupted_and_invalid_downloads_clean_up_temp_files() {
            let dir = TempDir::new("crushml_hf_bad");
            let repo = HfRepo::parse("hf://acme/bad").unwrap();
            let dest_dir = ensure_cache_dir(dir.path(), &repo).unwrap();
            let final_path = dest_dir.join(HF_MODEL_FILENAME);

            // Content-Length mismatch (truncated)
            let trunc = ScriptedFetcher::new(vec![Ok(HttpResponse::Ok {
                content_length: Some(100),
                reader: Box::new(Cursor::new(vec![0u8; 10])),
            })]);
            assert!(resolve_and_cache(dir.path(), &repo, &trunc)
                .unwrap_err()
                .contains("Incomplete model download"));
            assert!(!final_path.exists());
            assert!(list_temp_files(&dest_dir).is_empty());

            // Mid-stream I/O error
            let io_err = ScriptedFetcher::new(vec![Ok(HttpResponse::Ok {
                content_length: None,
                reader: Box::new(FailingReader),
            })]);
            assert!(resolve_and_cache(dir.path(), &repo, &io_err)
                .unwrap_err()
                .contains("Interrupted or failed"));
            assert!(!final_path.exists());
            assert!(list_temp_files(&dest_dir).is_empty());

            // Invalid safetensors payload
            let invalid = ScriptedFetcher::new(vec![Ok(HttpResponse::Ok {
                content_length: Some(12),
                reader: Box::new(Cursor::new(b"<html>nope!<".to_vec())),
            })]);
            assert!(resolve_and_cache(dir.path(), &repo, &invalid)
                .unwrap_err()
                .contains("not a valid .safetensors model"));
            assert!(!final_path.exists());
            assert!(list_temp_files(&dest_dir).is_empty());
        }

        #[test]
        fn existing_corrupted_cache_file_is_never_overwritten() {
            let dir = TempDir::new("crushml_hf_corrupt");
            let repo = HfRepo::parse("hf://acme/corrupt").unwrap();
            let dest_dir = ensure_cache_dir(dir.path(), &repo).unwrap();
            let final_path = dest_dir.join(HF_MODEL_FILENAME);
            std::fs::write(&final_path, b"corrupted-bytes").unwrap();

            let fetcher = ScriptedFetcher::new(vec![]);
            let err = resolve_and_cache(dir.path(), &repo, &fetcher).unwrap_err();
            assert!(err.contains("corrupted"));
            assert_eq!(fetcher.calls(), 0);
            assert_eq!(std::fs::read(&final_path).unwrap(), b"corrupted-bytes");
        }

        #[test]
        fn non_regular_cache_entry_is_rejected() {
            let dir = TempDir::new("crushml_hf_dir_collision");
            let repo = HfRepo::parse("hf://acme/entry").unwrap();
            let dest_dir = ensure_cache_dir(dir.path(), &repo).unwrap();
            let final_path = dest_dir.join(HF_MODEL_FILENAME);
            std::fs::create_dir(&final_path).unwrap();

            let fetcher = ScriptedFetcher::new(vec![]);
            let err = resolve_and_cache(dir.path(), &repo, &fetcher).unwrap_err();
            assert!(err.contains("non-file entry"));
            assert_eq!(fetcher.calls(), 0);
        }

        #[cfg(unix)]
        #[test]
        fn symlink_cache_entry_and_dir_are_rejected() {
            use std::os::unix::fs::symlink;

            let dir = TempDir::new("crushml_hf_symlink");
            let target = dir.path().join("target.safetensors");
            let bytes = make_valid_safetensors_bytes(dir.path());
            std::fs::write(&target, &bytes).unwrap();

            let repo = HfRepo::parse("hf://acme/sym").unwrap();
            let dest_dir = ensure_cache_dir(dir.path(), &repo).unwrap();
            let final_path = dest_dir.join(HF_MODEL_FILENAME);
            symlink(&target, &final_path).unwrap();

            let fetcher = ScriptedFetcher::new(vec![]);
            let err = resolve_and_cache(dir.path(), &repo, &fetcher).unwrap_err();
            assert!(err.contains("symlink"));
            assert_eq!(fetcher.calls(), 0);
        }

        #[test]
        fn concurrent_publication_preserves_winner_without_overwrite() {
            let dir = TempDir::new("crushml_hf_race");
            let bytes_a = make_valid_safetensors_bytes(dir.path());
            let bytes_b = {
                let tmp = dir.path().join("fixture_b.safetensors");
                let tensor = TensorData::from_f32("w", vec![2, 2], &[9.0, 8.0, 7.0, 6.0]);
                write_safetensors(&tmp, &[tensor], None).unwrap();
                std::fs::read(&tmp).unwrap()
            };
            let repo = HfRepo::parse("hf://acme/race").unwrap();
            let barrier = Arc::new(Barrier::new(2));

            struct BarrierReader {
                inner: Cursor<Vec<u8>>,
                barrier: Option<Arc<Barrier>>,
            }
            impl Read for BarrierReader {
                fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                    if let Some(b) = self.barrier.take() {
                        b.wait();
                    }
                    self.inner.read(buf)
                }
            }

            let root = dir.path().to_path_buf();
            let r1 = repo.clone();
            let b1 = barrier.clone();
            let t1 = std::thread::spawn(move || {
                let f = ScriptedFetcher::new(vec![Ok(HttpResponse::Ok {
                    content_length: Some(bytes_a.len() as u64),
                    reader: Box::new(BarrierReader {
                        inner: Cursor::new(bytes_a),
                        barrier: Some(b1),
                    }),
                })]);
                resolve_and_cache(&root, &r1, &f)
            });

            let root2 = dir.path().to_path_buf();
            let r2 = repo.clone();
            let t2 = std::thread::spawn(move || {
                let f = ScriptedFetcher::new(vec![Ok(HttpResponse::Ok {
                    content_length: Some(bytes_b.len() as u64),
                    reader: Box::new(BarrierReader {
                        inner: Cursor::new(bytes_b),
                        barrier: Some(barrier),
                    }),
                })]);
                resolve_and_cache(&root2, &r2, &f)
            });

            let p1 = t1.join().unwrap().unwrap();
            let p2 = t2.join().unwrap().unwrap();
            assert_eq!(p1, p2);
            assert!(crate::safetensors::SafetensorsReader::open(&p1).is_ok());
            assert!(list_temp_files(p1.parent().unwrap()).is_empty());
        }

        #[test]
        fn ureq_adapter_handles_local_http_errors_and_sanitizes_messages() {
            let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
            let addr = server.server_addr().to_ip().unwrap();
            let handle = std::thread::spawn(move || {
                for expected in [401u16, 403, 404, 206] {
                    if let Ok(req) = server.recv() {
                        let resp = tiny_http::Response::from_string("SECRET_BODY_DO_NOT_LEAK")
                            .with_status_code(expected);
                        let _ = req.respond(resp);
                    }
                }
            });

            // Use an agent with https_only(false) strictly in this loopback unit test
            // to exercise UreqFetcher's HTTP status mapping without external Internet.
            let fetcher = UreqFetcher {
                agent: ureq::AgentBuilder::new()
                    .https_only(false)
                    .redirects(0)
                    .timeout_connect(CONNECT_TIMEOUT)
                    .timeout_read(READ_TIMEOUT)
                    .build(),
            };
            for (code, expected_substr) in [
                (401, "401 Unauthorized"),
                (403, "403 Forbidden"),
                (404, "404 Not Found"),
                (206, "206 Partial Content"),
            ] {
                let err = fetcher
                    .get(&format!("http://{addr}/test-{code}?secret=LEAKQUERY"))
                    .err()
                    .unwrap();
                assert!(
                    err.contains(expected_substr),
                    "expected {expected_substr} in: {err}"
                );
                assert!(!err.contains("SECRET_BODY_DO_NOT_LEAK"));
                assert!(!err.contains("LEAKQUERY"));
            }
            handle.join().unwrap();

            // Production UreqFetcher::new() MUST reject plain HTTP via https_only(true).
            let prod = UreqFetcher::new();
            let err = prod.get(&format!("http://{addr}/plain")).err().unwrap();
            assert!(err.contains("HTTPS"));
        }

        #[test]
        fn ureq_adapter_streams_complete_body_from_local_server() {
            let dir = TempDir::new("crushml_hf_loopback");
            let bytes = make_valid_safetensors_bytes(dir.path());
            let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
            let addr = server.server_addr().to_ip().unwrap();
            let payload = bytes.clone();
            let handle = std::thread::spawn(move || {
                let req = server.recv().unwrap();
                let resp = tiny_http::Response::from_data(payload).with_status_code(200);
                let _ = req.respond(resp);
            });

            let fetcher = UreqFetcher {
                agent: ureq::AgentBuilder::new()
                    .https_only(false)
                    .redirects(0)
                    .timeout_connect(CONNECT_TIMEOUT)
                    .timeout_read(READ_TIMEOUT)
                    .build(),
            };
            match fetcher
                .get(&format!("http://{addr}/model.safetensors"))
                .unwrap()
            {
                HttpResponse::Ok {
                    content_length,
                    mut reader,
                } => {
                    assert_eq!(content_length, Some(bytes.len() as u64));
                    let mut received = Vec::new();
                    reader.read_to_end(&mut received).unwrap();
                    assert_eq!(received, bytes);
                }
                HttpResponse::Redirect { .. } => panic!("unexpected redirect"),
            }
            handle.join().unwrap();
        }

        #[test]
        fn ureq_adapter_returns_redirect_without_following_internally() {
            let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
            let addr = server.server_addr().to_ip().unwrap();
            let handle = std::thread::spawn(move || {
                let req = server.recv().unwrap();
                let header = tiny_http::Header::from_bytes(
                    &b"Location"[..],
                    &b"https://cdn.example.invalid/model.safetensors?sig=abc"[..],
                )
                .unwrap();
                let resp = tiny_http::Response::empty(307).with_header(header);
                let _ = req.respond(resp);
            });

            let fetcher = UreqFetcher {
                agent: ureq::AgentBuilder::new()
                    .https_only(false)
                    .redirects(0)
                    .timeout_connect(CONNECT_TIMEOUT)
                    .timeout_read(READ_TIMEOUT)
                    .build(),
            };
            match fetcher.get(&format!("http://{addr}/resolve")).unwrap() {
                HttpResponse::Redirect { status, location } => {
                    assert_eq!(status, 307);
                    assert_eq!(
                        location.as_deref(),
                        Some("https://cdn.example.invalid/model.safetensors?sig=abc")
                    );
                }
                HttpResponse::Ok { .. } => panic!("expected redirect"),
            }
            handle.join().unwrap();
        }

        #[test]
        fn io_errors_distinguish_not_found_and_permission_denied() {
            let path = Path::new("missing/model.safetensors");
            let not_found = std::io::Error::new(std::io::ErrorKind::NotFound, "absent");
            let denied = std::io::Error::new(std::io::ErrorKind::PermissionDenied, "denied");
            assert!(describe_io_error("reading cache", path, &not_found).contains("Path not found"));
            assert!(describe_io_error("reading cache", path, &denied).contains("Permission denied"));

            let missing_root = TempDir::new("crushml_hf_missing_root")
                .path()
                .join("does_not_exist");
            let repo = HfRepo::parse("hf://acme/missing").unwrap();
            let err = ensure_cache_dir(&missing_root, &repo).unwrap_err();
            assert!(err.contains("Path not found"), "unexpected error: {err}");
        }
    }
}
