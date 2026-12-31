# NOTICE

`safetensors` (`Blood-Libs/safetensors`) is an independent, clean-room pure Blood
implementation of the **HuggingFace SafeTensors** binary tensor storage format, featuring a
dedicated single-pass JSON header parser, strict security validator, zero-copy tensor views,
zero-allocation streaming scanner, typed weight readers, and byte-aligned serializer.

## Upstream Reference Studied

- **Project:** `huggingface/safetensors` (crate `safetensors` `0.8.0` on crates.io, `0.9.0-dev.0` on `main`)
  - **Repository:** <https://github.com/huggingface/safetensors>
  - **Release Tag `v0.8.0` SHA:** `a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6`
  - **HEAD Commit SHA studied:** `82651113813c334ef323ff567dc0373a78f84253`
  - **Original Authors:** Hugging Face Inc. and contributors
  - **Original License:** `Apache-2.0`

## Specifications Implemented

- **HuggingFace SafeTensors Format Specification:** 8-byte little-endian `u64` header length
  prefix (`<= 100_000_000` B), UTF-8 RFC 8259 JSON header padded with `0x20` to 8-byte
  alignment, optional string-only `"__metadata__"` object, all 22 official tensor dtypes
  (`BOOL`, `F4`, `F6_E2M3`, `F6_E3M2`, `U8`, `I8`, `F8_E5M2`, `F8_E4M3`, `F8_E8M0`,
  `F8_E4M3FNUZ`, `F8_E5M2FNUZ`, `I16`, `U16`, `F16`, `BF16`, `I32`, `U32`, `F32`, `C64`,
  `F64`, `I64`, `U64`), strict contiguous non-overlapping zero-gap offset validation,
  checked overflow and sub-byte alignment validation, and exact buffer coverage verification.
- **IEEE-754 / OCP Microscaling Numeric Conversions:** `F16` (binary16), `BF16` (bfloat16),
  `F8_E4M3` (E4M3FN), `F8_E5M2`, `F4` nibble unpacking, and `C64` complex pairs.

This repository contains no code copied verbatim from any upstream Rust crate; all Blood
source files are original implementations written in Blood `v0.0.26` and licensed under the
Apache License, Version 2.0 (see `LICENSE`).
