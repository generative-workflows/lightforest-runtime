use anyhow::{Context, Result, ensure};
use lzma_rust2::XzReader;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Display, Formatter};
use std::fs::{self, File};
use std::io::{self, BufReader, Read, Seek, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use tar::Archive;
use target_lexicon::Triple;
use tempfile::{NamedTempFile, tempdir_in};
use zip::ZipArchive;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Catalog {
    schema_version: u32,
    #[serde(default)]
    series: BTreeMap<String, Requirements>,
    packages: BTreeMap<String, Package>,
    distributions: Vec<Distribution>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Distribution {
    id: String,
    packages: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Package {
    version: String,
    target: Triple,
    series: Option<String>,
    #[serde(default)]
    requires: Requirements,
    url: String,
    sha256: String,
    /// Exact archive paths mapped to installed paths for tar.xz packages.
    #[serde(default)]
    files: BTreeMap<PathBuf, PathBuf>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Requirements {
    cuda: Option<Cuda>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cuda {
    #[serde(default)]
    min_driver: BTreeMap<String, String>,
    compute_capability: Option<Range>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Range {
    min: String,
    max: String,
}

/// A validated set of portable distributions, in selection order.
pub struct Manifest(Catalog);

impl Manifest {
    pub fn parse(input: &str) -> Result<Self> {
        let manifest = Self(toml::from_str(input)?);
        manifest.validate()?;
        Ok(manifest)
    }

    pub fn ids(&self) -> impl Iterator<Item = &str> {
        self.0.distributions.iter().map(|d| d.id.as_str())
    }
}

fn version(value: &str) -> Result<[u32; 3]> {
    let parts: Vec<_> = value.split('.').collect();
    ensure!((2..=3).contains(&parts.len()), "invalid version {value}");
    let mut result = [0; 3];
    for (slot, part) in result.iter_mut().zip(parts) {
        *slot = part
            .parse()
            .with_context(|| format!("invalid version {value}"))?;
    }
    Ok(result)
}

impl Requirements {
    fn validate(&self) -> Result<()> {
        if let Some(cuda) = &self.cuda {
            for (os, driver) in &cuda.min_driver {
                ensure!(
                    matches!(os.as_str(), "linux" | "windows"),
                    "unsupported driver OS {os}"
                );
                version(driver)?;
            }
            if let Some(range) = &cuda.compute_capability {
                ensure!(
                    version(&range.min)? <= version(&range.max)?,
                    "inverted compute capability range"
                );
            }
        }
        Ok(())
    }
}

impl Manifest {
    fn validate(&self) -> Result<()> {
        ensure!(self.0.schema_version == 1, "unsupported schema version");
        ensure!(!self.0.distributions.is_empty(), "no distributions");
        for requirements in self.0.series.values() {
            requirements.validate()?;
        }
        for (name, package) in &self.0.packages {
            ensure!(
                !package.version.trim().is_empty(),
                "missing version for {name}"
            );
            ensure!(
                package.url.starts_with("https://"),
                "expected HTTPS URL for {name}"
            );
            ensure!(
                package.sha256.len() == 64 && package.sha256.bytes().all(|c| c.is_ascii_hexdigit()),
                "invalid SHA256 for {name}"
            );
            if let Some(series) = &package.series {
                ensure!(
                    self.0.series.contains_key(series),
                    "unknown series {series} for {name}"
                );
            }
            ensure!(
                package.url.ends_with(".tar.xz") == !package.files.is_empty(),
                "only tar.xz packages require file mappings: {name}"
            );
            let mut destinations = BTreeSet::new();
            for (source, destination) in &package.files {
                for path in [source, destination] {
                    ensure!(
                        !path.as_os_str().is_empty()
                            && path.components().all(|c| matches!(c, Component::Normal(_))),
                        "invalid package path {}",
                        path.display()
                    );
                }
                ensure!(
                    destinations.insert(destination),
                    "duplicate destination {}",
                    destination.display()
                );
            }
            package.requires.validate()?;
            let os = package.target.operating_system.to_string();
            for cuda in self.cuda_requirements(package) {
                ensure!(
                    cuda.min_driver.is_empty() || cuda.min_driver.contains_key(&os),
                    "missing {os} driver threshold for {name}"
                );
            }
        }
        let mut ids = BTreeSet::new();
        for d in &self.0.distributions {
            ensure!(
                !d.id.is_empty()
                    && d.id
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
                    && ids.insert(&d.id),
                "invalid or duplicate distribution id {}",
                d.id
            );
            ensure!(!d.packages.is_empty(), "empty distribution {}", d.id);
            let mut seen = BTreeSet::new();
            let mut target = None;
            for name in &d.packages {
                ensure!(seen.insert(name), "duplicate package {name} in {}", d.id);
                let package = self
                    .0
                    .packages
                    .get(name)
                    .with_context(|| format!("unknown package {name} in {}", d.id))?;
                ensure!(
                    target.is_none_or(|t| t == &package.target),
                    "mixed targets in {}",
                    d.id
                );
                target = Some(&package.target);
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct Hardware {
    pub target: Triple,
    pub cuda_devices: Vec<CudaDevice>,
}

#[derive(Debug)]
pub struct CudaDevice {
    driver: [u32; 3],
    capability: [u32; 3],
}

impl CudaDevice {
    pub fn new(driver: &str, capability: &str) -> Result<Self> {
        Ok(Self {
            driver: version(driver)?,
            capability: version(capability)?,
        })
    }
}

impl Manifest {
    fn cuda_requirements<'a>(&'a self, package: &'a Package) -> impl Iterator<Item = &'a Cuda> {
        package
            .series
            .iter()
            .map(|key| &self.0.series[key])
            .chain([&package.requires])
            .filter_map(|r| r.cuda.as_ref())
    }

    fn distribution(&self, id: &str) -> Result<&Distribution> {
        self.0
            .distributions
            .iter()
            .find(|d| d.id == id)
            .with_context(|| format!("unknown distribution {id}"))
    }

    pub fn select(&self, hardware: &Hardware) -> Result<&str> {
        self.0
            .distributions
            .iter()
            .find(|d| self.check(d, hardware).is_ok())
            .map(|d| d.id.as_str())
            .with_context(|| format!("no compatible distribution for {}", hardware.target))
    }

    pub fn compatible(&self, id: &str, hardware: &Hardware) -> Result<()> {
        self.check(self.distribution(id)?, hardware)
    }

    fn check(&self, distribution: &Distribution, hardware: &Hardware) -> Result<()> {
        let mut candidates: Vec<_> = hardware.cuda_devices.iter().collect();
        for name in &distribution.packages {
            let package = &self.0.packages[name];
            ensure!(
                package.target == hardware.target,
                "requires {}",
                package.target
            );
            for cuda in self.cuda_requirements(package) {
                ensure!(!candidates.is_empty(), "no detected CUDA device");
                if let Some(min) = cuda
                    .min_driver
                    .get(&hardware.target.operating_system.to_string())
                {
                    let required = version(min)?;
                    candidates.retain(|gpu| gpu.driver >= required);
                    ensure!(
                        !candidates.is_empty(),
                        "{name} needs NVIDIA driver >= {min}"
                    );
                }
                if let Some(range) = &cuda.compute_capability {
                    let bounds = version(&range.min)?..=version(&range.max)?;
                    candidates.retain(|gpu| bounds.contains(&gpu.capability));
                    ensure!(
                        !candidates.is_empty(),
                        "{name} needs compute capability {} through {}",
                        range.min,
                        range.max
                    );
                }
            }
        }
        Ok(())
    }
}

impl Package {
    // Only regular files explicitly named in the manifest are materialized.
    // Mapping directly to the SONAME avoids following archive symlinks.
    fn visit_tar(
        &self,
        file: File,
        mut visit: impl FnMut(&Path, &mut dyn Read) -> Result<()>,
    ) -> Result<()> {
        let mut archive = Archive::new(XzReader::new(BufReader::new(file), true));
        let mut found = BTreeSet::new();
        for entry in archive.entries()? {
            let mut entry = entry?;
            let Some(destination) = self.files.get(entry.path()?.as_ref()) else {
                continue;
            };
            ensure!(
                entry.header().entry_type().is_file(),
                "expected regular file for {}",
                destination.display()
            );
            ensure!(
                found.insert(destination),
                "duplicate archive entry for {}",
                destination.display()
            );
            visit(destination, &mut entry)
                .with_context(|| format!("processing {}", destination.display()))?;
        }
        for (source, destination) in &self.files {
            ensure!(
                found.contains(destination),
                "missing archive entry {}",
                source.display()
            );
        }
        Ok(())
    }

    fn checked_file(&self, mut file: File) -> Result<File> {
        let mut hash = Sha256::new();
        io::copy(&mut file, &mut hash)?;
        let actual = format!("{:x}", hash.finalize());
        ensure!(
            actual.eq_ignore_ascii_case(&self.sha256),
            "SHA256 mismatch for {} (expected {}, got {actual})",
            self.url,
            self.sha256
        );
        file.rewind()?;
        Ok(file)
    }

    fn cache_path(&self, cache: &Path) -> PathBuf {
        let extension = if self.files.is_empty() {
            "zip"
        } else {
            "tar.xz"
        };
        cache.join(format!("{}.{extension}", self.sha256))
    }

    fn zip(&self, file: File) -> Result<ZipArchive<File>> {
        let archive = ZipArchive::new(file)?;
        ensure!(!archive.is_empty(), "empty archive for {}", self.url);
        Ok(archive)
    }

    fn archive(&self, cache: &Path) -> Result<File> {
        let path = self.cache_path(cache);
        if !path.exists() {
            let tmp = NamedTempFile::new_in(cache)?;
            let status = Command::new("curl")
                .args([
                    "--proto",
                    "=https",
                    "--fail",
                    "--location",
                    "--retry",
                    "2",
                    "--show-error",
                    "--silent",
                ])
                .arg(&self.url)
                .stdout(tmp.reopen()?)
                .status()
                .context("run curl to download package")?;
            ensure!(status.success(), "download failed for {}", self.url);
            let file = self.checked_file(tmp.reopen()?)?;
            tmp.persist(&path)?;
            return Ok(file);
        }
        self.checked_file(File::open(&path)?)
            .with_context(|| format!("checking {}", path.display()))
    }
}

impl Manifest {
    fn environment(&self, d: &Distribution) -> String {
        let mut hash = Sha256::new();
        for name in &d.packages {
            let package = &self.0.packages[name];
            hash.update(&package.sha256);
            for (source, destination) in &package.files {
                for path in [source, destination] {
                    hash.update(path.as_os_str().as_encoded_bytes());
                    hash.update([0]);
                }
            }
        }
        format!("{}-{:x}", d.id, hash.finalize())
    }

    /// Stage every package before changing the active environment.
    pub fn install(&self, id: &str, root: &Path) -> Result<PathBuf> {
        let d = self.distribution(id)?;
        let cache = root.join("cache");
        fs::create_dir_all(&cache)?;
        let name = self.environment(d);
        let env = root.join(&name);
        if env.exists() {
            self.verify_files(d, root)?;
        } else {
            let stage = tempdir_in(root)?;
            for key in &d.packages {
                let package = &self.0.packages[key];
                let file = package.archive(&cache)?;
                if !package.files.is_empty() {
                    package.visit_tar(file, |destination, input| {
                        let path = stage.path().join(destination);
                        fs::create_dir_all(path.parent().context("missing parent")?)?;
                        io::copy(input, &mut File::create_new(path)?)?;
                        Ok(())
                    })?;
                    continue;
                }
                let mut zip = package.zip(file)?;
                for i in 0..zip.len() {
                    let mut entry = zip.by_index(i)?;
                    let file = stage
                        .path()
                        .join(entry.enclosed_name().context("invalid archive path")?);
                    ensure!(!entry.is_symlink(), "symlinks are unsupported in {key}");
                    if entry.is_dir() {
                        fs::create_dir_all(file)?;
                        continue;
                    }
                    fs::create_dir_all(file.parent().context("missing parent")?)?;
                    let mut output = File::create_new(&file)
                        .with_context(|| format!("creating {}", file.display()))?;
                    io::copy(&mut entry, &mut output)?;
                    #[cfg(unix)]
                    if let Some(mode) = entry.unix_mode() {
                        use std::os::unix::fs::PermissionsExt;
                        output.set_permissions(fs::Permissions::from_mode(mode & 0o777))?;
                    }
                }
            }
            fs::rename(stage.path(), &env)?;
        }
        let mut active = NamedTempFile::new_in(root)?;
        writeln!(active, "{name}")?;
        active.persist(root.join("active"))?;
        Ok(env)
    }

    pub fn verify(&self, root: &Path) -> Result<&str> {
        let active = fs::read_to_string(root.join("active")).context("read active installation")?;
        let d = self
            .0
            .distributions
            .iter()
            .find(|d| self.environment(d) == active.trim())
            .context("active installation does not match manifest")?;
        self.verify_files(d, root)?;
        Ok(&d.id)
    }

    fn verify_files(&self, d: &Distribution, root: &Path) -> Result<()> {
        let env = root.join(self.environment(d));
        let mut buffer = vec![0; 64 * 1024];
        for key in &d.packages {
            let package = &self.0.packages[key];
            let archive = package.cache_path(&root.join("cache"));
            let file = package.checked_file(
                File::open(&archive).with_context(|| format!("opening {}", archive.display()))?,
            )?;
            if !package.files.is_empty() {
                package.visit_tar(file, |destination, input| {
                    let mut expected = Sha256::new();
                    io::copy(input, &mut expected)?;
                    let mut actual = Sha256::new();
                    io::copy(&mut File::open(env.join(destination))?, &mut actual)?;
                    ensure!(
                        actual.finalize() == expected.finalize(),
                        "installed file changed"
                    );
                    Ok(())
                })?;
                continue;
            }
            let mut zip = package.zip(file)?;
            for i in 0..zip.len() {
                let entry = zip.by_index_raw(i)?;
                if entry.is_dir() {
                    continue;
                }
                let path = env.join(entry.enclosed_name().context("invalid archive path")?);
                let mut file =
                    File::open(&path).with_context(|| format!("opening {}", path.display()))?;
                let mut crc = crc32fast::Hasher::new();
                loop {
                    let n = file.read(&mut buffer)?;
                    if n == 0 {
                        break;
                    }
                    crc.update(&buffer[..n]);
                }
                ensure!(
                    file.metadata()?.len() == entry.size() && crc.finalize() == entry.crc32(),
                    "installed file changed: {}",
                    path.display()
                );
            }
        }
        Ok(())
    }
}

impl Hardware {
    /// A failed GPU probe still permits CPU distributions.
    pub fn detect() -> (Self, Option<String>) {
        let mut hardware = Self {
            target: Triple::host(),
            cuda_devices: Vec::new(),
        };
        let warning = match Command::new("nvidia-smi")
            .args([
                "--query-gpu=driver_version,compute_cap",
                "--format=csv,noheader,nounits",
            ])
            .output()
        {
            Ok(output) if output.status.success() => {
                let mut warning = None;
                for row in String::from_utf8_lossy(&output.stdout).lines() {
                    match row
                        .split_once(',')
                        .and_then(|(d, c)| CudaDevice::new(d.trim(), c.trim()).ok())
                    {
                        Some(gpu) => hardware.cuda_devices.push(gpu),
                        None => warning = Some(format!("unrecognized nvidia-smi output: {row}")),
                    }
                }
                warning
            }
            Ok(output) => Some(format!("nvidia-smi failed ({})", output.status)),
            Err(e) => Some(format!("could not run nvidia-smi: {e}")),
        };
        (hardware, warning)
    }
}

impl Display for CudaDevice {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let [major, minor, patch] = self.driver;
        let [sm, revision, _] = self.capability;
        write!(
            f,
            "NVIDIA driver {major}.{minor}.{patch:02}, compute capability {sm}.{revision}"
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lzma_rust2::{XzOptions, XzWriter};
    use tar::{Builder, EntryType, Header};
    use tempfile::tempdir;
    use zip::{ZipWriter, write::SimpleFileOptions};
    const SAMPLE: &str = r#"
schema_version = 1
[series.gpu]
cuda.min_driver.linux = "580.65.06"

[packages.gpu]
target = "x86_64-unknown-linux-gnu"
version = "1"
series = "gpu"
requires.cuda.compute_capability = { min = "7.5", max = "12.1" }
url = "https://example.org/gpu.zip"
sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"

[packages.cpu]
target = "x86_64-unknown-linux-gnu"
version = "1"
url = "https://example.org/cpu.zip"
sha256 = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"

[[distributions]]
id = "gpu"
packages = ["gpu"]
[[distributions]]
id = "cpu"
packages = ["cpu"]
"#;

    #[test]
    fn manifest_lists_distributions_in_preference_order() {
        let manifest = Manifest::parse(include_str!("../manifest.toml")).unwrap();
        assert_eq!(
            manifest.ids().collect::<Vec<_>>(),
            ["linux-x64-cu132", "linux-x64-cpu"]
        );
    }

    #[test]
    fn rejects_invalid_pins_references_and_requirements() {
        let source = SAMPLE;
        for (from, to) in [
            ("schema_version = 1", "schema_version = 2"),
            ("cpu\"]", "missing\"]"),
            ("series = \"gpu\"", "series = \"missing\""),
            ("min_driver", "min_drivers"),
            ("580.65.06", "invalid"),
            ("7.5", "99.0"),
            ("bbbbbbbb", "X"),
            ("id = \"cpu\"", "id = \"gpu\""),
            ("https://", "http://"),
        ] {
            assert!(
                Manifest::parse(&source.replace(from, to)).is_err(),
                "{from}"
            );
        }
    }

    #[test]
    fn selects_first_match_with_all_constraints_on_one_device() -> Result<()> {
        let manifest = Manifest::parse(SAMPLE)?;
        let mut hardware = Hardware {
            target: "x86_64-unknown-linux-gnu".parse()?,
            cuda_devices: vec![],
        };
        assert_eq!(manifest.select(&hardware)?, "cpu");
        hardware
            .cuda_devices
            .push(CudaDevice::new("580.65.05", "8.9")?);
        hardware.cuda_devices.push(CudaDevice::new("590.0", "6.1")?);
        hardware
            .cuda_devices
            .push(CudaDevice::new("590.0", "13.0")?);
        assert_eq!(manifest.select(&hardware)?, "cpu");
        hardware
            .cuda_devices
            .push(CudaDevice::new("580.65.06", "7.5")?);
        assert_eq!(manifest.select(&hardware)?, "gpu");
        hardware.target = "aarch64-apple-darwin".parse()?;
        assert!(manifest.select(&hardware).is_err());
        Ok(())
    }

    #[test]
    fn first_match_respects_order_even_when_cpu_comes_first() -> Result<()> {
        let (packages, distributions) = SAMPLE.split_once("[[distributions]]").unwrap();
        let (gpu, cpu) = distributions.split_once("[[distributions]]").unwrap();
        let source = format!("{packages}[[distributions]]{cpu}[[distributions]]{gpu}");
        let manifest = Manifest::parse(&source)?;
        let hardware = Hardware {
            target: "x86_64-unknown-linux-gnu".parse()?,
            cuda_devices: vec![CudaDevice::new("590.0", "12.1")?],
        };
        manifest.compatible("gpu", &hardware)?;
        assert_eq!(manifest.select(&hardware)?, "cpu");
        Ok(())
    }

    #[test]
    fn offline_install_checks_archive_and_detects_changed_files() -> Result<()> {
        let root = tempdir()?;
        let cache = root.path().join("cache");
        fs::create_dir(&cache)?;
        let mut zip = ZipWriter::new(io::Cursor::new(Vec::new()));
        zip.start_file("libtorch/test.txt", SimpleFileOptions::default())?;
        zip.write_all(b"test")?;
        let bytes = zip.finish()?.into_inner();
        let hash = format!("{:x}", Sha256::digest(&bytes));
        let source = SAMPLE.replace(
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            &hash,
        );
        let manifest = Manifest::parse(&source)?;
        let archive = cache.join(format!("{hash}.zip"));
        fs::write(&archive, &bytes)?;
        let env = manifest.install("cpu", root.path())?;
        assert_eq!(manifest.verify(root.path())?, "cpu");
        // A corrupt archive for another distribution must not replace the active one.
        fs::write(cache.join(format!("{}.zip", "a".repeat(64))), "broken")?;
        assert!(manifest.install("gpu", root.path()).is_err());
        assert_eq!(manifest.verify(root.path())?, "cpu");
        fs::write(env.join("libtorch/test.txt"), "edit")?;
        assert!(manifest.verify(root.path()).is_err());
        fs::write(&archive, "corrupt")?;
        assert!(manifest.install("cpu", root.path()).is_err());
        Ok(())
    }

    #[test]
    fn mapped_tar_install_is_atomic_and_verified() -> Result<()> {
        let root = tempdir()?;
        let cache = root.path().join("cache");
        fs::create_dir(&cache)?;
        let mut tar = Builder::new(XzWriter::new(Vec::new(), XzOptions::default())?);
        let mut header = Header::new_gnu();
        header.set_size(4);
        tar.append_data(&mut header, "pkg/lib.so.1.2", &b"abcd"[..])?;
        header.set_size(0);
        header.set_entry_type(EntryType::Symlink);
        tar.append_link(&mut header, "pkg/lib.so", "../../outside")?;
        let bytes = tar.into_inner()?.finish()?;
        let hash = format!("{:x}", Sha256::digest(&bytes));
        fs::write(cache.join(format!("{hash}.tar.xz")), bytes)?;
        let source = SAMPLE
            .replace("cpu.zip", "cpu.tar.xz")
            .replace(&"b".repeat(64), &hash)
            .replace(
                "[[distributions]]\nid = \"gpu\"",
                r#"[packages.cpu.files]
"pkg/lib.so.1.2" = "libtorch/lib/lib.so.1"
[[distributions]]
id = "gpu""#,
            );
        let manifest = Manifest::parse(&source)?;
        let env = manifest.install("cpu", root.path())?;
        let installed = env.join("libtorch/lib/lib.so.1");
        assert_eq!(fs::read(&installed)?, b"abcd");
        assert!(!env.join("pkg").exists());
        assert_eq!(manifest.verify(root.path())?, "cpu");
        assert!(Manifest::parse(&source.replace("libtorch/lib", "../outside")).is_err());
        for path in ["pkg/missing", "pkg/lib.so"] {
            let changed = Manifest::parse(&source.replace("pkg/lib.so.1.2", path))?;
            assert!(changed.install("cpu", root.path()).is_err());
            assert_eq!(manifest.verify(root.path())?, "cpu");
        }
        // Two packages targeting the same file must not overwrite one another.
        let duplicate = source
            .replace("[packages.cpu]", "[packages.second]")
            .replace("[packages.cpu.files]", "[packages.second.files]");
        let second = duplicate
            .split_once("[packages.second]")
            .unwrap()
            .1
            .split_once("[[distributions]]")
            .unwrap()
            .0;
        let collision = format!("{source}\n[packages.second]{second}")
            .replace("packages = [\"cpu\"]", "packages = [\"cpu\", \"second\"]");
        assert!(
            Manifest::parse(&collision)?
                .install("cpu", root.path())
                .is_err()
        );
        assert_eq!(manifest.verify(root.path())?, "cpu");
        fs::write(installed, b"edit")?;
        assert!(manifest.verify(root.path()).is_err());
        Ok(())
    }

    #[test]
    fn missing_platform_driver_threshold_is_an_error() {
        let source = SAMPLE.replace("min_driver.linux", "min_driver.windows");
        assert!(Manifest::parse(&source).is_err());
    }
}
