# `safetensors` — Pure Blood Zero-Copy HuggingFace SafeTensors Codec & Strict Validator

<!-- blood-libs:install:start -->
> **Install (Blood `v0.0.26`):** `blood pkg add github:Blood-Libs/safetensors@v0.1.0 --name safetensors` · Pure Blood (`caps: []`, `0 unsafe`, native + freestanding `wasm32-unknown-unknown`).
<!-- blood-libs:install:end -->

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

## License & Credits

Licensed under the **Apache License, Version 2.0** (see [LICENSE](LICENSE)). Clean-room Blood
implementation referencing `huggingface/safetensors` (`0.8.0`, Apache-2.0) — see
[NOTICE.md](NOTICE.md).
