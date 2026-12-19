#!/bin/sh
# Builds the two WASM binaries of the benchmark from src/ (needs cargo with the
# wasm32-unknown-unknown target, and wasm-opt from binaryen):
#   shufflesnap.wasm       baseline WASM
#   shufflesnap_simd.wasm  the same code compiled with 128-bit SIMD allowed (auto-vectorized)
# Both are committed, so the benchmark runs without Rust. cargo's output stays in target/.
set -eu
cd "$(dirname "$0")"
TARGET=wasm32-unknown-unknown
OUT=release/shufflesnap_wasm.wasm

cargo build --release --target $TARGET --target-dir target/base
wasm-opt -O3 "target/base/$TARGET/$OUT" -o shufflesnap.wasm

RUSTFLAGS="-C target-feature=+simd128" cargo build --release --target $TARGET --target-dir target/simd
wasm-opt -O3 "target/simd/$TARGET/$OUT" -o shufflesnap_simd.wasm

ls -l shufflesnap.wasm shufflesnap_simd.wasm
