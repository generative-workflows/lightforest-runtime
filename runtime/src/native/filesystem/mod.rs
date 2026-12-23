mod file;

use std::collections::HashMap;
use std::ffi::OsString;
use std::fs;
use std::io::{self, Error, ErrorKind};
use std::path::Path;

use cap_std::{
    ambient_authority,
    fs::{self as cap, Dir, Metadata},
};

pub use file::{File, OpenMode, writer};

/// Access granted to files and directories under one virtual mount.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum FilesystemAccess {
    ReadOnly,
    ReadWrite,
}

struct Mount {
    dir: Dir,
    access: FilesystemAccess,
}

enum Roots {
    Mounted(HashMap<String, Mount>),
    Global,
}

/// Filesystem access for one instance. Empty by default.
pub struct FilesystemContext(Roots);

fn valid_component(name: &str) -> bool {
    !matches!(name, "" | "." | "..") && !name.contains(['/', '\\', ':', '\0'])
}

impl Default for FilesystemContext {
    fn default() -> Self {
        Self(Roots::Mounted(HashMap::new()))
    }
}

impl FilesystemContext {
    pub fn new() -> Self {
        Self::default()
    }

    /// Allow native host paths with the host process's filesystem permissions.
    pub fn global() -> Self {
        Self(Roots::Global)
    }

    /// Mount a host directory at a unique top-level name, such as "models".
    pub fn mount(
        mut self,
        name: &str,
        path: impl AsRef<Path>,
        access: FilesystemAccess,
    ) -> io::Result<Self> {
        let Roots::Mounted(mounts) = &mut self.0 else {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "global filesystems cannot have mounts",
            ));
        };
        if !valid_component(name) {
            return Err(Error::new(ErrorKind::InvalidInput, "invalid mount name"));
        }
        if mounts.contains_key(name) {
            return Err(Error::new(ErrorKind::AlreadyExists, "duplicate mount"));
        }
        let dir = Dir::open_ambient_dir(path, ambient_authority())?;
        mounts.insert(name.to_owned(), Mount { dir, access });
        Ok(self)
    }

    /// Open a file for reading using the same path rules as the script.
    pub fn open(&self, path: &str) -> io::Result<fs::File> {
        open(self, path, OpenMode::Read)
    }

    fn resolve<'a>(&'a self, path: &'a str, access: FilesystemAccess) -> io::Result<Location<'a>> {
        let Roots::Mounted(mounts) = &self.0 else {
            return Ok(Location::Host(path));
        };
        let invalid = || Error::new(ErrorKind::InvalidInput, "invalid virtual file path");
        let path = path.strip_prefix('/').ok_or_else(invalid)?;
        let (name, relative) = match path.split_once('/') {
            Some((name, relative)) if relative.split('/').all(valid_component) => (name, relative),
            Some(_) => return Err(invalid()),
            None if access == FilesystemAccess::ReadOnly => (path, "."),
            None => return Err(invalid()),
        };
        let mount = mounts
            .get(name)
            .ok_or_else(|| Error::new(ErrorKind::PermissionDenied, "unknown mount"))?;
        if access == FilesystemAccess::ReadWrite && mount.access == FilesystemAccess::ReadOnly {
            return Err(Error::new(ErrorKind::PermissionDenied, "read-only mount"));
        }
        Ok(Location::Mounted(&mount.dir, relative))
    }
}

enum Location<'a> {
    Host(&'a str),
    Mounted(&'a Dir, &'a str),
}

pub fn open(ctx: &FilesystemContext, path: &str, mode: OpenMode) -> io::Result<fs::File> {
    let access = if mode == OpenMode::Read {
        FilesystemAccess::ReadOnly
    } else {
        FilesystemAccess::ReadWrite
    };
    let options = mode.options();
    let file = match ctx.resolve(path, access)? {
        Location::Host(path) => cap::File::open_ambient_with(path, &options, ambient_authority())?,
        Location::Mounted(dir, path) => dir.open_with(path, &options)?,
    };
    if !file.metadata()?.is_file() {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "expected a regular file",
        ));
    }
    Ok(file.into_std())
}

pub fn metadata(ctx: &FilesystemContext, path: &str) -> io::Result<Metadata> {
    match ctx.resolve(path, FilesystemAccess::ReadOnly)? {
        Location::Host(path) => fs::metadata(path).map(Metadata::from_just_metadata),
        Location::Mounted(dir, path) => dir.metadata(path),
    }
}

pub fn exists(ctx: &FilesystemContext, path: &str) -> io::Result<bool> {
    match metadata(ctx, path) {
        Ok(_) => Ok(true),
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err),
    }
}

fn filename(name: OsString) -> io::Result<String> {
    name.into_string()
        .map_err(|_| Error::new(ErrorKind::InvalidData, "filename is not UTF-8"))
}

pub fn list(ctx: &FilesystemContext, path: &str) -> io::Result<Vec<String>> {
    if let (Roots::Mounted(mounts), "/") = (&ctx.0, path) {
        return Ok(mounts.keys().cloned().collect());
    }
    match ctx.resolve(path, FilesystemAccess::ReadOnly)? {
        Location::Host(path) => fs::read_dir(path)?
            .map(|e| filename(e?.file_name()))
            .collect(),
        Location::Mounted(dir, path) => dir
            .read_dir(path)?
            .map(|e| filename(e?.file_name()))
            .collect(),
    }
}

pub fn create_directory(ctx: &FilesystemContext, path: &str, recursive: bool) -> io::Result<()> {
    match ctx.resolve(path, FilesystemAccess::ReadWrite)? {
        Location::Host(path) if recursive => fs::create_dir_all(path),
        Location::Host(path) => fs::create_dir(path),
        Location::Mounted(dir, path) if recursive => dir.create_dir_all(path),
        Location::Mounted(dir, path) => dir.create_dir(path),
    }
}

pub fn remove_directory(ctx: &FilesystemContext, path: &str, recursive: bool) -> io::Result<()> {
    match ctx.resolve(path, FilesystemAccess::ReadWrite)? {
        Location::Host(path) if recursive => fs::remove_dir_all(path),
        Location::Host(path) => fs::remove_dir(path),
        Location::Mounted(dir, path) if recursive => dir.remove_dir_all(path),
        Location::Mounted(dir, path) => dir.remove_dir(path),
    }
}

pub fn remove_file(ctx: &FilesystemContext, path: &str) -> io::Result<()> {
    match ctx.resolve(path, FilesystemAccess::ReadWrite)? {
        Location::Host(path) => fs::remove_file(path),
        Location::Mounted(dir, path) => dir.remove_file(path),
    }
}

pub fn rename(ctx: &FilesystemContext, from: &str, to: &str) -> io::Result<()> {
    let source = ctx.resolve(from, FilesystemAccess::ReadWrite)?;
    let target = ctx.resolve(to, FilesystemAccess::ReadWrite)?;
    match (source, target) {
        (Location::Host(src), Location::Host(dst)) => fs::rename(src, dst),
        (Location::Mounted(a, src), Location::Mounted(b, dst)) if std::ptr::eq(a, b) => {
            a.rename(src, b, dst)
        }
        _ => Err(Error::new(
            ErrorKind::InvalidInput,
            "cannot rename across mounts",
        )),
    }
}

pub fn copy(ctx: &FilesystemContext, from: &str, to: &str) -> io::Result<()> {
    let source = ctx.resolve(from, FilesystemAccess::ReadOnly)?;
    let target = ctx.resolve(to, FilesystemAccess::ReadWrite)?;
    match (source, target) {
        (Location::Host(src), Location::Host(dst)) => fs::copy(src, dst)?,
        // The fclonefileat fast path in cap-std 4.0.3 can follow symlinks outside
        // the mount. Open the parent under the mount and pass only the filename.
        #[cfg(target_vendor = "apple")]
        (Location::Mounted(a, src), Location::Mounted(b, dst))
            if let Some((parent, name)) = dst.rsplit_once('/') =>
        {
            a.copy(src, &b.open_dir(parent)?, name)?
        }
        (Location::Mounted(a, src), Location::Mounted(b, dst)) => a.copy(src, b, dst)?,
        _ => {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "incompatible filesystem roots",
            ));
        }
    };
    Ok(())
}
