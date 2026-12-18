#!/bin/bash -eu
# Reference build script for OSS-Fuzz. Run from the root of the vmaf repository
# with the usual $CC, $CFLAGS and $OUT set by the base image.

cd libvmaf
rm -rf build_fuzz
meson setup build_fuzz --default-library=static --buildtype=plain \
    -Dfuzzing_engine=libfuzzer \
    -Denable_tests=false -Denable_docs=false -Denable_tools=false -Denable_float=true \
    -Db_lundef=false
ninja -C build_fuzz fuzz/fuzz_pipeline fuzz/fuzz_options fuzz/fuzz_model fuzz/fuzz_video

python3 fuzz/make_corpus.py build_fuzz/corpus
for target in pipeline options model video; do
    cp build_fuzz/fuzz/fuzz_$target "$OUT/"
    (cd build_fuzz/corpus/$target && zip -q "$OUT/fuzz_${target}_seed_corpus.zip" *)
done
cp fuzz/dict/model.dict "$OUT/fuzz_model.dict"
cp fuzz/dict/y4m.dict "$OUT/fuzz_video.dict"
cp fuzz/dict/options.dict "$OUT/fuzz_options.dict"
