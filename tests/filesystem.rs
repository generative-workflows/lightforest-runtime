use std::fs;
use std::io::{Read, Write};

use lightforest_runtime::FilesystemContext;
use tempfile::tempdir;

#[test]
fn mounts_expose_only_read_only_files_under_virtual_paths() {
    let root = tempdir().unwrap();
    fs::write(root.path().join("weights"), "model").unwrap();
    let fs = FilesystemContext::new()
        .mount("models", root.path())
        .unwrap();
    let mut file = fs.open("/models/weights").unwrap();
    let mut data = String::new();
    file.read_to_string(&mut data).unwrap();
    assert_eq!(data, "model");
    assert!(file.write_all(b"bad").is_err());
    for path in [
        "models/weights",
        "/other/weights",
        "/models/../models/weights",
        "/models//weights",
        "/models/./weights",
        "/models/..\\weights",
    ] {
        assert!(fs.open(path).is_err(), "{path}");
    }
    assert!(fs.mount("models", root.path()).is_err());
    for name in [".", "..", "a/b", "a\\b", ""] {
        assert!(FilesystemContext::new().mount(name, root.path()).is_err());
    }
}

#[cfg(unix)]
#[test]
fn symlinks_cannot_escape_a_mount() {
    let root = tempdir().unwrap();
    fs::create_dir(root.path().join("models")).unwrap();
    fs::write(root.path().join("secret"), "private").unwrap();
    std::os::unix::fs::symlink("../secret", root.path().join("models/link")).unwrap();
    let fs = FilesystemContext::new()
        .mount("models", root.path().join("models"))
        .unwrap();
    assert!(fs.open("/models/link").is_err());
}
