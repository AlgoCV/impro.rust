# impro.rust — Rust bindings for ImPro

Rust wrappers for the [ImPro](https://github.com/AlgoCV/ipas.zig)
image-processing C library:

- `impro-ffi` — raw `bindgen`-style FFI for the C headers; links the static
  `libimpro.a`.
- `impro` — safe owning wrappers on top of `impro-ffi`.

## Linking against the C library

The prebuilt, desktop-only C binaries live in the [`impro.c`](../impro.c) binary
distribution, vendored here as the `impro.c` git submodule:

```sh
git submodule update --init
cargo test
```

`impro-ffi/build.rs` selects `impro.c/lib/<os>-<arch>/libimpro.a` based on the
Cargo target. Set `IMPRO_LIB_DIR` to override the directory that contains
`libimpro.a` (e.g. to point at a fresh `zig build` output).
