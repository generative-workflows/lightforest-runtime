use std::{env, error::Error, fs, path::PathBuf};

fn libtorch() -> Result<PathBuf, Box<dyn Error>> {
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    if let Some(path) = env::var_os("LIBTORCH") {
        return Ok(path.into());
    }
    println!("cargo:rerun-if-changed=../.dist/active");
    let active = fs::read_to_string("../.dist/active")
        .map_err(|e| format!("Run cargo run -p lfo-dist -- install or set LIBTORCH ({e})"))?;
    let name = active.trim();
    if name.is_empty()
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return Err("Invalid ../.dist/active, rerun cargo run -p lfo-dist -- install".into());
    }
    Ok(PathBuf::from("../.dist").join(name).join("libtorch"))
}

// Cargo applies link arguments only to this package's targets. Export them
// as metadata for executables that embed compute.
fn link_arg(name: &str, arg: &str) {
    println!("cargo:rustc-link-arg={arg}");
    println!("cargo:{name}={arg}");
}

fn main() -> Result<(), Box<dyn Error>> {
    for path in ["native", "src/inference/tensor/aten.rs", "luau"] {
        println!("cargo:rerun-if-changed={path}");
    }
    let torch = libtorch()?.canonicalize()?;
    let lib = torch.join("lib");
    if !lib.is_dir() || !torch.join("include").is_dir() {
        return Err(format!("Incomplete LibTorch installation at {}", torch.display()).into());
    }
    println!("cargo:rerun-if-changed={}", lib.display());
    let cuda = lib.join("libtorch_cuda.so").is_file();
    let mut build = cxx_build::bridge("src/inference/tensor/aten.rs");
    if cuda {
        println!("cargo:rerun-if-env-changed=CUDA_HOME");
        let include = env::var_os("CUDA_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("/usr/local/cuda"))
            .join("include");
        for header in [
            "cuda_runtime_api.h",
            "cusparse.h",
            "cublas_v2.h",
            "cublasLt.h",
            "cusolverDn.h",
        ] {
            let path = include.join(header);
            if !path.is_file() {
                return Err(format!(
                    "Missing {}. Install the CUDA Toolkit matching LibTorch and set CUDA_HOME to its root.",
                    path.display()
                ).into());
            }
            println!("cargo:rerun-if-changed={}", path.display());
        }
        build.include(include).define("LIGHTFOREST_CUDA", None);
    }
    build
        .file("native/aten.cpp")
        .include(torch.join("include"))
        .std("c++20")
        .flag_if_supported("-Wno-unused-parameter")
        .compile("lightforest-aten");
    println!("cargo:rustc-link-search=native={}", lib.display());
    for name in ["torch", "torch_cpu", "c10"] {
        println!("cargo:rustc-link-lib={name}");
    }
    let relative = match env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("linux") => {
            if cuda {
                println!("cargo:rustc-link-lib=torch_cuda");
                println!("cargo:rustc-link-lib=c10_cuda");
                // ATen registers CUDA kernels when the library loads, even when
                // the host references only generic ATen symbols.
                link_arg(
                    "cuda",
                    "-Wl,--push-state,--no-as-needed,-ltorch_cuda,--pop-state",
                );
            }
            "$ORIGIN/../lib"
        }
        Ok("macos") => "@loader_path/../lib",
        _ => return Ok(()),
    };
    link_arg("rpath", &format!("-Wl,-rpath,{relative}"));
    if env::var("PROFILE").as_deref() == Ok("debug") {
        link_arg("debug_rpath", &format!("-Wl,-rpath,{}", lib.display()));
    }
    Ok(())
}
