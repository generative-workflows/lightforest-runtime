fn main() {
    // Re-expand the embedded directory when modules are added or removed.
    println!("cargo:rerun-if-changed=std");
}
