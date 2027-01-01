# `safetensors` — Pure Blood Zero-Copy HuggingFace SafeTensors Codec & Strict Validator

<!-- blood-libs:header:start -->
<p align="left"><a href="https://github.com/Blood-Libs/safetensors/actions/workflows/ci.yml"><img src="https://github.com/Blood-Libs/safetensors/actions/workflows/ci.yml/badge.svg" alt="CI"></a> <img src="https://raw.githubusercontent.com/Blood-Libs/.github/main/assets/badges/blood-v0026.svg" alt="Blood v0.0.26"> <img src="https://raw.githubusercontent.com/Blood-Libs/.github/main/assets/badges/caps-empty.svg" alt="caps: []"> <img src="https://raw.githubusercontent.com/Blood-Libs/.github/main/assets/badges/unsafe-zero.svg" alt="0 unsafe"> <img src="https://raw.githubusercontent.com/Blood-Libs/.github/main/assets/badges/wasm-freestanding.svg" alt="wasm32 0 imports"> <img src="https://raw.githubusercontent.com/Blood-Libs/.github/main/assets/badges/license-apache2.svg" alt="Apache-2.0"> <a href="https://nerdofertas.com/"><img src="https://raw.githubusercontent.com/Blood-Libs/.github/main/assets/badges/sponsor-nerd-ofertas.svg" alt="sponsor: Nerd Ofertas"></a></p>

> **Install (`Blood v0.0.26`):** `blood pkg add github:Blood-Libs/safetensors@v0.1.0`
> **Docs & Benchmarks:** [blood-libs.github.io/safetensors/](https://blood-libs.github.io/safetensors/) · **Catalog:** [Blood-Libs Catalog](https://github.com/Blood-Libs/.github/blob/main/CATALOG.md) · **All 340 benchmarks:** [Blood-Libs/benchmarks](https://github.com/Blood-Libs/benchmarks) · **Category:** Data, Formats & Docs

| Target | Blood `v0.0.26` | Rust `1.101` | Delta |
|---|---:|---:|---|
| Native x86_64 | 0.051 ms | 0.107 ms | **Blood 2.11× faster** |
| WASM32 `Oz` gz | 17.5 KiB | 51.1 KiB | -66% |
| Native ELF / RSS | 187.7 KiB / 1892 KiB | 393.8 KiB / 2160 KiB | -52% ELF |
| LLVM Tests | 41/41 passed (0.76s) | N/A | `0 failed` |
<!-- blood-libs:header:end -->

Clean-room, zero-copy binary codec and strict security validator for **HuggingFace SafeTensors**
(the standard weight checkpoint format used by PyTorch, Transformers, vLLM, Candle, llama.cpp,
and ComfyUI) in pure **Blood `v0.0.26`**, inspired by `huggingface/safetensors` (`0.8.0`,
Apache-2.0).

## Highlights

- **Pure & freestanding:** `caps: []`, `0 unsafe`, `0 extern service`, zero external dependencies
  (`std` only), zero disk/network I/O — compiles and runs identically on native LLVM, BIR VM,
  and freestanding `wasm32-unknown-unknown` (`0` host imports).
- **All 22 official dtypes (`safetensors 0.8.0`):** `BOOL`, `F4`, `F6_E2M3`, `F6_E3M2`, `U8`,
  `I8`, `F8_E5M2`, `F8_E4M3`, `F8_E8M0`, `F8_E4M3FNUZ`, `F8_E5M2FNUZ`, `I16`, `U16`, `F16`,
  `BF16`, `I32`, `U32`, `F32`, `C64`, `F64`, `I64`, `U64` — with checked bit/byte sizing and
  sub-byte alignment validation.
- **Dedicated single-pass RFC 8259 JSON header parser:** parses directly into a flat arena
  (one contiguous name buffer, one flat shape arena, open-addressing FNV-1a O(1) lookup table)
  without constructing an intermediate `std.json.Value` tree or allocating per-tensor `Vec`s.
- **100% strict SafeTensors security invariants:**
  - `8`-byte `u64` little-endian length prefix (`0 < N <= 100_000_000`, `8 + N <= data.len()`).
  - SIMD UTF-8 validation (`std.bytes.validate_utf8`) and strict header start check (`'{'`, with
    optional `ParseOptions.v08_compat()` for leading JSON whitespace).
  - Rejects duplicate tensor names (including JSON Unicode escapes like `"\u0061"` vs `"a"`),
    duplicate `"__metadata__"` keys, non-string metadata values, unknown/missing/duplicate tensor
    descriptor fields, trailing commas, unescaped control bytes, and invalid UTF-16 surrogates.
  - Checked multiplication bounding non-zero dimensions even when a zero dimension is present
    (preventing stride overflows), sub-byte `(nelements * bitsize) % 8 == 0` enforcement,
    non-overlapping gap-free contiguous offset coverage from `0` to exact `data_len` (rejecting
    truncation AND polyglot trailing bytes).
- **Zero-allocation streaming API (`HeaderTensorIter` & `validate_and_scan`):** `@derive(Copy)`
  streaming scanner and fast-path validator proven at **0 heap allocations** via
  `@budget(max_heap_allocs: 0)`.
- **Zero-allocation typed weight readers (`numeric.blood`):** `read_f32_le`, `read_f64_le`,
  `read_f16_to_f32`, `read_bf16_to_f32`, `f8_e4m3_to_f32`, `f8_e5m2_to_f32`, `read_c64_le`,
  `read_f4_nibble`, `read_i64_le`, `read_i32_le`, `read_i16_le`, `read_u64_le`, `read_u32_le`,
  `read_u16_le`, `read_u8`, `read_i8`, `read_bool`, plus round-to-nearest-even `f32_to_f16_bits`
  and `f32_to_bf16_bits`.
- **Byte-exact serializer (`writer.blood`):** `serialize`, `serialize_into`, `serialize_views`,
  `serialize_with_metadata_map`, and `file_layout` — matches `huggingface/safetensors` descending
  dtype-alignment sorting, sorted `__metadata__` keys, RFC 8259 string escaping, and 8-byte
  `0x20` header alignment padding byte-for-byte.

## Installation

Add `safetensors` to your `package.blood`:

```blood
Package {
    name: "my_llm_loader"
    src: "."
    deps: [
        Dep { name: "safetensors", git: "https://github.com/Blood-Libs/safetensors", tag: "v0.1.0", caps: [] }
    ]
    caps: []
}
```

## Quick Start

### Zero-Copy Deserialization & O(1) Tensor Lookup

```blood
let st: safetensors.SafeTensors = safetensors.deserialize(file_bytes)?
let q_proj: safetensors.TensorView = st.tensor("model.layers.0.self_attn.q_proj.weight")?
let w0: f32 = safetensors.read_bf16_to_f32(q_proj.data, 0u64)?
let _ = (st.len(), q_proj.dtype, q_proj.shape.len(), w0)
```

### Zero-Allocation Streaming Scan (`@budget(max_heap_allocs: 0)`)

```blood
let summary: safetensors.ScanSummary = safetensors.validate_and_scan(file_bytes)?
let it: safetensors.HeaderTensorIter = safetensors.HeaderTensorIter.new(file_bytes)?
loop {
    match it.next()? {
        .Some(t) => {
            let _ = (t.name_raw.len(), t.dtype, t.rank, t.data.len())
        },
        .None => break,
    }
}
assert it.is_contiguous_and_complete()
```

### Byte-Aligned Serialization (`serialize` & `serialize_into`)

```blood
let w: safetensors.TensorInput = safetensors.TensorInput.new(
    "attn.0",
    .F32,
    [1u64, 2u64, 3u64],
    raw_f32_bytes,
)?
let meta: Vec<safetensors.MetadataPair> = [
    safetensors.MetadataPair.new("format", "pt"),
]
let out: Vec<u8> = safetensors.serialize([move w], meta.view_of())?
```

## Module Overview

| File | Responsibility |
|---|---|
| `error.blood` | Zero-allocation `@derive(Copy, Eq, Show)` `SafeTensorError` & `JsonErrorCode` taxonomy |
| `dtype.blood` | All 22 official `Dtype` variants, `bitsize`, `alignment`, `rank`, zero-alloc `parse_dtype_bytes`, checked `byte_size` / `shape_byte_size` / `shape_nelements` |
| `numeric.blood` | Zero-alloc typed weight readers (`F32`, `F64`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `F4`, `C64`, ints, `BOOL`) and IEEE-754 half/bfloat16 encoders |
| `parser.blood` | Single-pass RFC 8259 JSON scanner, strict security validator, flat-arena `Metadata`, zero-copy `SafeTensors` / `TensorView`, and `@derive(Copy)` zero-alloc `HeaderTensorIter` / `validate_and_scan` |
| `writer.blood` | `serialize`, `serialize_into`, `serialize_views`, `serialize_views_into`, `serialize_with_metadata_map`, `file_layout`, RFC 8259 escaping, 8-byte `0x20` padding |
| `dtype_and_numeric_tests.blood` | 10 tests covering all 22 dtypes, sub-byte alignment, overflow, and exact IEEE-754/BF16/FP8 numeric conversions |
| `parser_and_writer_tests.blood` | 25 tests covering upstream byte-exact vectors, JSON escapes/surrogates, scalars/empty/out-of-order tensors, all security attack vectors, and 150-tensor rehashing |
| `property_and_budget_tests.blood` | 6 tests: `@budget(max_heap_allocs: 0)` proofs, `std.Tape` round-trip property tests across all 22 dtypes, zero-trap fuzzing, and exhaustive `F16`/`BF16` bit round-trips |

## Feature Parity vs Upstream (`huggingface/safetensors` `0.8.0` / `main`)

| Feature | Status | Notes |
|---|---|---|
| All 22 official dtypes (`BOOL`..`U64`, `F4`, `F6_*`, `F8_*`, `C64`) | Full | Identical wire names, bit widths, and alignment rank order |
| Header length prefix (`N <= 100_000_000`, `8 + N <= len`) & SIMD UTF-8 | Full | Strict `header_bytes[0] == '{'` default + `ParseOptions.v08_compat()` for leading whitespace |
| Strict JSON header validation & duplicate key rejection | Full | Rejects duplicate tensor keys (incl. `\uXXXX` escapes), duplicate metadata keys, non-string metadata, unknown/missing/duplicate tensor fields |
| Contiguous non-overlapping offset & exact buffer coverage validation | Full | Rejects overlaps, gaps, `start > end`, truncated payloads, polyglot trailing bytes, and zero-dim stride overflows |
| Zero-copy `SafeTensors` / `TensorView` lookup & `Metadata` | Full | Flat arena + O(1) open-addressing hash lookup with **0 allocs** on `st.tensor(name)` (Rust clones `shape: Vec<usize>`) |
| Zero-allocation streaming API (`HeaderTensorIter` / `validate_and_scan`) | Beyond upstream | `@derive(Copy)` 0-heap-alloc streaming scanner & canonical fast-path validator |
| Typed weight readers (`F16`/`BF16`/`F8`/`F32`/`F64`/`C64`/ints) | Beyond upstream | Pure Blood IEEE-754 & OCP FP8 decoding without external crates |
| `serialize` / `serialize_into` / `file_layout` | Full | Byte-for-byte identical output to `huggingface/safetensors` (8-byte `0x20` padding, descending dtype alignment sort, sorted metadata keys) |
| Direct file I/O (`serialize_to_file`, `mmap`) | Out of scope | Pure `caps: []` in-memory core by design for freestanding `wasm32-unknown-unknown` compatibility |

## Verification

```sh
blood check
blood lint
blood test --engine vm
```

All **41 tests** pass with `0` failures, `0` skipped, `0` refused, and `0` lint findings.

<!-- blood-libs:benchmarks:start -->
## Benchmarks (Blood `v0.0.26` / pkg `v0.1.0` vs Rust `1.101`)

Measured on Linux x86_64 (AMD Ryzen 9 9950X3D, Ubuntu 24.04 Docker, Clang 18.1.3, LLD/`wasm-ld` 18.1.3, `rustc 1.101.0`, Node.js v22.24.0 V8, `wasm-opt` 108, `gzip -9 -n`) against `safetensors` 0.8.0 using identical fixtures, identical FNV-1a 64-bit output checksums (`5430789233741592432`), ABBA interleaving, and `5×` liveness gates. Full harness and all 159 libraries: [`Blood-Libs/benchmarks`](https://github.com/Blood-Libs/benchmarks).

**Workload:** 150-safetensors Benchmark Workload (HuggingFace SafeTensors Deserialize + Strict Validation + Lookup)

| Metric | Blood `v0.0.26` (`0 unsafe`) | Rust `1.101` (`lto=fat`) | Comparison |
|---|---:|---:|---|
| **Native x86_64 speed** (median, 15 ABBA) | 0.051 ms/call | 0.107 ms/call | **Blood 2.11× faster** |
| **Native Peak RSS** (`/usr/bin/time -v`) | 1892 KiB | 2160 KiB | -12% |
| **Native ELF binary** (stripped release) | 187.7 KiB | 393.8 KiB | -52% |
| **Release build time** (cold) | 1.6s | 6.6s | 4.1× faster Blood build |
| **WASM32 speed** (Node V8, 0 host imports) | 0.064 ms/call | 0.133 ms/call | **Blood 2.08× faster** |
| **WASM32 `speed` size** (raw / `gzip -9 -n`) | 63.1 KiB / **21.7 KiB** | 158.9 KiB / 66.5 KiB | -67% gzip |
| **WASM32 `size + wasm-opt -Oz`** (raw / gz) | 38.9 KiB / **17.5 KiB** | 114.6 KiB / 51.1 KiB | -66% gzip |
| **Native LLVM test suite** (`--engine native`) | `ok listed=0 picked=41 executed=41 passed=41 failed=0 skipped=0 refused=0` (0.76s) | — | 0 failed, 0 refused |

> **Honest note:** **Blood is 2.11× faster natively** (`0.051 ms` vs `0.107 ms`) and **Blood is 2.08× faster in WASM32** (-66% `Oz` gz), with `0 unsafe`, `caps: []`, -52% native ELF, and -12% Peak RSS.
<!-- blood-libs:benchmarks:end -->

<!-- blood-libs:sponsor:start -->
## Sponsor

<p align="center">
  <a href="https://nerdofertas.com/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Blood-Libs/.github/main/assets/sponsor-strip-dark.svg">
      <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Blood-Libs/.github/main/assets/sponsor-strip-light.svg">
      <img alt="Maintained and sponsored by Nerd Ofertas (nerdofertas.com)" src="https://raw.githubusercontent.com/Blood-Libs/.github/main/assets/sponsor-strip-light.svg" width="100%">
    </picture>
  </a>
</p>

Maintained and sponsored by [Nerd Ofertas](https://nerdofertas.com/).
<!-- blood-libs:sponsor:end -->

## License & Credits

Licensed under the **Apache License, Version 2.0** (see [LICENSE](LICENSE)). Clean-room Blood
implementation referencing `huggingface/safetensors` (`0.8.0`, Apache-2.0) — see
[NOTICE.md](NOTICE.md).
