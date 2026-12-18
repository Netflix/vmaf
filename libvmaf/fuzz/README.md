# Fuzzing libvmaf

Harnesses use the libFuzzer entry point `LLVMFuzzerTestOneInput`, so they build with
libFuzzer (clang).

| harness | input |
|---|---|
| `fuzz_pipeline` | a header (pixel format, bit depth, size, frames, threads, features, options) followed by picture bytes. Runs the frames with SIMD enabled and again with SIMD disabled and aborts when an integer feature score differs. |
| `fuzz_options` | a feature name followed by NUL separated option key and value strings, run through `vmaf_use_feature` and two small frames. |
| `fuzz_model` | a flag byte followed by JSON model text (flag bit 3 selects the model collection loader). |
| `fuzz_video` | a 6 byte header followed by a y4m stream or a raw yuv stream, read through the CLI's `video_input` readers. |

Not covered yet: `tools/cli_parse.c` (it calls `exit()` on errors).

## Build

```
CC=clang meson setup build_fuzz -Dfuzzing_engine=libfuzzer -Db_sanitize=address,undefined \
    -Db_lundef=false -Denable_float=true -Denable_tests=false -Denable_docs=false
ninja -C build_fuzz
python3 fuzz/make_corpus.py corpus
build_fuzz/fuzz/fuzz_model -dict=fuzz/dict/model.dict corpus/model
```

The library is compiled with `-fsanitize=fuzzer-no-link` so libFuzzer sees its coverage.
A saved crash input is replayed by passing it as the only argument, for example
`build_fuzz/fuzz/fuzz_model crash-<hash>`.

`oss-fuzz-build.sh` is the OSS-Fuzz build script (libFuzzer engine).

Dictionaries are in `dict/`: `model.dict`, `y4m.dict` (for `fuzz_video`) and `options.dict`.
