use std::{env, error::Error, fs, path::PathBuf};

fn libtorch() -> Result<PathBuf, Box<dyn Error>> {
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    if let Some(path) = env::var_os("LIBTORCH") {
        return Ok(path.into());
    }
    println!("cargo:rerun-if-changed=.dist/active");
    let active = fs::read_to_string(".dist/active")
        .map_err(|e| format!("Run cargo run -p lfo-dist -- install or set LIBTORCH ({e})"))?;
    let name = active.trim();
    if name.is_empty()
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return Err("Invalid .dist/active, rerun cargo run -p lfo-dist -- install".into());
    }
    Ok(PathBuf::from(".dist").join(name).join("libtorch"))
}

fn main() -> Result<(), Box<dyn Error>> {
    for path in ["native", "src/tensor/aten.rs", "std"] {
        println!("cargo:rerun-if-changed={path}");
    }
    let torch = libtorch()?.canonicalize()?;
    let lib = torch.join("lib");
    if !lib.is_dir() || !torch.join("include").is_dir() {
        return Err(format!("Incomplete LibTorch installation at {}", torch.display()).into());
    }
    println!("cargo:rerun-if-changed={}", lib.display());
    cxx_build::bridge("src/tensor/aten.rs")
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
            if lib.join("libtorch_cuda.so").is_file() {
                println!("cargo:rustc-link-lib=torch_cuda");
                println!("cargo:rustc-link-lib=c10_cuda");
                // ATen registers CUDA kernels when the library loads, even when
                // the host references only generic ATen symbols.
                println!(
                    "cargo:rustc-link-arg=-Wl,--push-state,--no-as-needed,-ltorch_cuda,--pop-state"
                );
            }
            "$ORIGIN/../lib"
        }
        Ok("macos") => "@loader_path/../lib",
        _ => return Ok(()),
    };
    println!("cargo:rustc-link-arg=-Wl,-rpath,{relative}");
    if env::var("PROFILE").as_deref() == Ok("debug") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
    }
    Ok(())
}
