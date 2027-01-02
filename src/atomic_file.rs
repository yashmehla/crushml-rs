//! Output files that only appear under their final name once they are complete.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// A file that is written under a temporary name in the directory of its target.
///
/// [`AtomicFile::persist`] gives it the final name. If it is dropped before that, for
/// example because of an error, the temporary file is deleted and the target is untouched.
pub(crate) struct AtomicFile {
    /// `None` once the file is closed.
    file: Option<File>,
    temp: PathBuf,
    target: PathBuf,
    replace: bool,
}

impl AtomicFile {
    /// Start a file that must not exist yet, neither now nor when it is persisted.
    pub(crate) fn create_new(target: &Path) -> io::Result<Self> {
        // Persisting checks again, but by then all the work is done. This also finds
        // dangling symlinks.
        match fs::symlink_metadata(target) {
            Ok(_) => Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "the file already exists",
            )),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                Self::create_temp(target.to_path_buf(), false)
            }
            Err(e) => Err(e),
        }
    }

    /// Start a file that replaces `target` if it exists, like `File::create`.
    pub(crate) fn create(target: &Path) -> io::Result<Self> {
        // Opening it for writing refuses what `File::create` would: directories and
        // files without write permission.
        let existing = match OpenOptions::new().write(true).open(target) {
            Ok(file) => file.metadata()?,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                return Self::create_temp(target.to_path_buf(), true);
            }
            Err(e) => return Err(e),
        };
        if !existing.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "not a regular file",
            ));
        }
        // Replace the file a symlink points to, not the symlink.
        let this = Self::create_temp(fs::canonicalize(target)?, true)?;
        fs::set_permissions(&this.temp, existing.permissions())?;
        Ok(this)
    }

    fn create_temp(target: PathBuf, replace: bool) -> io::Result<Self> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        loop {
            // Without the name of the target, which may already be as long as allowed.
            let temp = target.with_file_name(format!(
                ".crushml-{}-{nanos}-{}.tmp",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            match OpenOptions::new().write(true).create_new(true).open(&temp) {
                Ok(file) => {
                    return Ok(Self {
                        file: Some(file),
                        temp,
                        target,
                        replace,
                    })
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
    }

    /// Close the file and give it its final name.
    pub(crate) fn persist(mut self) -> io::Result<()> {
        // Windows can't rename a file that is still open.
        self.file = None;
        if self.replace {
            return fs::rename(&self.temp, &self.target);
        }
        // A rename would replace a file that was created in the meantime. A hard link
        // fails instead, and dropping `self` removes the temporary name.
        if fs::hard_link(&self.temp, &self.target).is_ok() {
            return Ok(());
        }
        persist_without_link(&self.temp, &self.target)
    }
}

/// For file systems without hard links, such as exFAT: reserve the name with an empty
/// file, which fails if it is taken, and replace that one.
fn persist_without_link(temp: &Path, target: &Path) -> io::Result<()> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(target)?;
    let result = fs::rename(temp, target);
    if result.is_err() {
        let _ = fs::remove_file(target);
    }
    result
}

impl Write for AtomicFile {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.file.as_mut().expect("open until persisted").write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.as_mut().expect("open until persisted").flush()
    }
}

impl Drop for AtomicFile {
    fn drop(&mut self) {
        self.file = None;
        // Already gone if it was renamed.
        let _ = fs::remove_file(&self.temp);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "crushml_atomic_{label}_{}_{}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn names(&self) -> Vec<String> {
            let mut names: Vec<String> = fs::read_dir(&self.0)
                .unwrap()
                .map(|entry| entry.unwrap().file_name().into_string().unwrap())
                .collect();
            names.sort();
            names
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn the_target_appears_only_when_persisted() {
        let dir = TempDir::new("persist");
        let target = dir.0.join("out.bin");
        let mut file = AtomicFile::create_new(&target).unwrap();
        file.write_all(b"data").unwrap();
        assert!(!target.exists());
        assert_eq!(dir.names().len(), 1);
        file.persist().unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"data");
        assert_eq!(dir.names(), ["out.bin"]);
    }

    #[test]
    fn a_dropped_file_leaves_nothing() {
        let dir = TempDir::new("drop");
        let old = dir.0.join("old.bin");
        fs::write(&old, b"old").unwrap();
        for file in [
            AtomicFile::create_new(&dir.0.join("new.bin")),
            AtomicFile::create(&old),
        ] {
            file.unwrap().write_all(b"half").unwrap();
        }
        assert_eq!(dir.names(), ["old.bin"]);
        assert_eq!(fs::read(&old).unwrap(), b"old");
    }

    #[test]
    fn create_new_never_replaces_a_file() {
        let dir = TempDir::new("no_clobber");
        let target = dir.0.join("out.bin");
        // Created by someone else while ours is being written.
        let mut file = AtomicFile::create_new(&target).unwrap();
        file.write_all(b"ours").unwrap();
        fs::write(&target, b"theirs").unwrap();
        let error = file.persist().unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);

        let error = AtomicFile::create_new(&target).err().unwrap();
        assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read(&target).unwrap(), b"theirs");
        assert_eq!(dir.names(), ["out.bin"]);
    }

    #[test]
    fn the_fallback_without_hard_links_never_replaces_a_file() {
        let dir = TempDir::new("fallback");
        let (temp, target) = (dir.0.join("temp"), dir.0.join("out.bin"));
        fs::write(&temp, b"ours").unwrap();
        persist_without_link(&temp, &target).unwrap();
        assert_eq!(dir.names(), ["out.bin"]);

        fs::write(&temp, b"second").unwrap();
        let error = persist_without_link(&temp, &target).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read(&target).unwrap(), b"ours");

        // A failed rename gives the reserved name back.
        fs::remove_file(&temp).unwrap();
        let other = dir.0.join("other.bin");
        assert!(persist_without_link(&temp, &other).is_err());
        assert_eq!(dir.names(), ["out.bin"]);
    }

    #[test]
    fn create_replaces_a_file_but_not_a_directory() {
        let dir = TempDir::new("replace");
        let target = dir.0.join("out.bin");
        for contents in [b"first", b"again"] {
            let mut file = AtomicFile::create(&target).unwrap();
            file.write_all(contents).unwrap();
            file.persist().unwrap();
            assert_eq!(fs::read(&target).unwrap(), contents);
        }
        assert!(AtomicFile::create(&dir.0).is_err());
        assert_eq!(dir.names(), ["out.bin"]);
    }

    #[cfg(unix)]
    #[test]
    fn create_keeps_symlinks_and_permissions() {
        use std::os::unix::fs::{symlink, PermissionsExt};

        let dir = TempDir::new("symlink");
        let (target, link) = (dir.0.join("out.bin"), dir.0.join("link"));
        fs::write(&target, b"old").unwrap();
        fs::set_permissions(&target, fs::Permissions::from_mode(0o600)).unwrap();
        symlink(&target, &link).unwrap();

        assert!(AtomicFile::create_new(&link).is_err());
        let mut file = AtomicFile::create(&link).unwrap();
        file.write_all(b"new").unwrap();
        file.persist().unwrap();
        assert!(fs::symlink_metadata(&link).unwrap().is_symlink());
        assert_eq!(fs::read(&target).unwrap(), b"new");
        let mode = fs::metadata(&target).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);

        let dangling = dir.0.join("dangling");
        symlink(dir.0.join("nowhere"), &dangling).unwrap();
        assert!(AtomicFile::create_new(&dangling).is_err());
    }
}
