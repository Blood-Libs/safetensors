# Changelog

All notable changes to `safetensors` will be documented in this file.

## [0.1.0] - 2026-12-31

### Added
- **Zero-allocation error taxonomy (`error.blood`):**
  - `@derive(Copy, Eq, Show)` `SafeTensorError` and `JsonErrorCode` covering `HeaderTooSmall`,
    `HeaderTooLarge`, `InvalidHeaderLength`, `InvalidHeader` (UTF-8), `InvalidHeaderStart`,
    `InvalidHeaderDeserialization`, `TensorNotFound`, `InvalidOffset`, `TensorInvalidInfo`,
    `InvalidTensorView`, `MetadataIncompleteBuffer`, `ValidationOverflow`, `MisalignedSlice`,
    `ShapeRankExceeded`, and `ElementOutOfBounds`.
- **Official SafeTensors dtypes (`dtype.blood`):**
  - All 22 official `huggingface/safetensors 0.8.0` dtypes (`BOOL`, `F4`, `F6_E2M3`, `F6_E3M2`,
    `U8`, `I8`, `F8_E5M2`, `F8_E4M3`, `F8_E8M0`, `F8_E4M3FNUZ`, `F8_E5M2FNUZ`, `I16`, `U16`,
    `F16`, `BF16`, `I32`, `U32`, `F32`, `C64`, `F64`, `I64`, `U64`) with `bitsize()`, `size()`,
    `alignment()`, `rank()`, `as_str()`, zero-alloc `parse_dtype_bytes()`, and checked
    `byte_size()` / `shape_byte_size()` / `shape_nelements()` (including non-zero dimension
    overflow hardening even when a zero dimension is present).
- **Zero-allocation typed numeric weight readers (`numeric.blood`):**
  - `read_bool`, `read_u8`, `read_i8`, `read_u16_le`, `read_i16_le`, `read_u32_le`,
    `read_i32_le`, `read_u64_le`, `read_i64_le`, `read_f32_le`, `read_f64_le`, `read_c64_le`,
    `read_f4_nibble`, IEEE-754 `f16_bits_to_f32` / `read_f16_to_f32` / `f32_to_f16_bits`,
    `bf16_bits_to_f32` / `read_bf16_to_f32` / `f32_to_bf16_bits`, `f8_e4m3_to_f32`, and
    `f8_e5m2_to_f32`.
- **Single-pass JSON parser, strict validator & zero-copy views (`parser.blood`):**
  - Flat-arena `Metadata` and zero-copy `SafeTensors` / `TensorView` with O(1) open-addressing
    FNV-1a name lookup (0 heap allocations on lookup), SIMD UTF-8 header validation, full
    RFC 8259 string/surrogate unescaping, strict duplicate key and unknown/missing field rejection,
    non-overlapping contiguous offset validation, and exact buffer coverage checks.
  - Zero-allocation `@derive(Copy)` streaming `HeaderTensorIter` and `validate_and_scan`
    (with 0-alloc fast path on canonical sorted files and automatic full fallback).
- **Byte-exact serializer (`writer.blood`):**
  - `serialize`, `serialize_into`, `serialize_views`, `serialize_views_into`,
    `serialize_with_metadata_map`, `file_layout`, and `file_layout_views` matching
    `huggingface/safetensors` descending alignment rank ordering, sorted `__metadata__` keys,
    RFC 8259 JSON escaping, and 8-byte `0x20` header alignment padding.
- **Verification suite (41 tests):**
  - 10 tests in `dtype_and_numeric_tests.blood`, 25 tests in `parser_and_writer_tests.blood`,
    and 6 tests in `property_and_budget_tests.blood` including three `@budget(max_heap_allocs: 0)`
    proofs and three `std.Tape` property/fuzz test suites.
