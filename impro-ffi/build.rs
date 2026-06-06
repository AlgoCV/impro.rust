#![allow(missing_docs)]

use std::{env, path::PathBuf};

/// Maps the Cargo target (`CARGO_CFG_TARGET_OS` / `CARGO_CFG_TARGET_ARCH`) to the
/// `<os>-<arch>` subdirectory layout shipped by the `impro.c` binary
/// distribution (see `impro.c/lib/<os>-<arch>/libimpro.a`).
fn target_subdir() -> String {
    let os = env::var("CARGO_CFG_TARGET_OS").expect("CARGO_CFG_TARGET_OS");
    let arch = env::var("CARGO_CFG_TARGET_ARCH").expect("CARGO_CFG_TARGET_ARCH");
    let os = match os.as_str() {
        "macos" => "macos",
        "linux" => "linux",
        "windows" => "windows",
        other => panic!("unsupported target OS for impro.c binaries: {other}"),
    };
    format!("{os}-{arch}")
}

fn main() {
    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .expect("impro-ffi must live under the workspace root");

    // `IMPRO_LIB_DIR` overrides the directory that contains `libimpro.a`.
    // Otherwise we resolve it from the `impro.c` submodule using the
    // per-target `<os>-<arch>` layout.
    let lib_dir = env::var_os("IMPRO_LIB_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| repo_root.join("impro.c").join("lib").join(target_subdir()));

    let impro = lib_dir.join("libimpro.a");
    if !impro.is_file() {
        panic!(
            "missing ImPro static library in {}; initialise the `impro.c` submodule \
             (`git submodule update --init`) or set IMPRO_LIB_DIR",
            lib_dir.display()
        );
    }

    println!("cargo:rerun-if-env-changed=IMPRO_LIB_DIR");
    println!("cargo:rerun-if-changed={}", impro.display());
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=static=impro");
}
