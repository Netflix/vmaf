fuzzing_engine = get_option('fuzzing_engine')
if fuzzing_engine == 'none'
    subdir_done()
endif

fuzz_ldflags = ['-fsanitize=fuzzer']

fuzz_libvmaf = get_option('default_library') == 'both' ? libvmaf.get_static_lib() : libvmaf
fuzz_deps = [thread_lib, cuda_dependency, stdatomic_dependency]

fuzz_pipeline = executable('fuzz_pipeline',
    ['fuzz_pipeline.c'],
    include_directories : [libvmaf_inc],
    link_with : fuzz_libvmaf,
    link_args : fuzz_ldflags,
    dependencies : fuzz_deps,
)

fuzz_options = executable('fuzz_options',
    ['fuzz_options.c'],
    include_directories : [libvmaf_inc],
    link_with : fuzz_libvmaf,
    link_args : fuzz_ldflags,
    dependencies : fuzz_deps,
)

fuzz_model = executable('fuzz_model',
    ['fuzz_model.c', '../src/dict.c', '../src/pdjson.c', '../src/read_json_model.c',
     '../src/log.c', json_model_c_sources],
    include_directories : [libvmaf_inc, include_directories('../src')],
    link_with : fuzz_libvmaf,
    link_args : fuzz_ldflags,
    c_args : vmaf_cflags_common,
    dependencies : fuzz_deps,
    objects : libsvm_static_lib.extract_all_objects(recursive: true),
)

fuzz_video = executable('fuzz_video',
    ['fuzz_video.c', '../tools/y4m_input.c', '../tools/yuv_input.c', '../tools/vidinput.c'],
    include_directories : [libvmaf_inc, include_directories('../tools')],
    link_with : fuzz_libvmaf,
    link_args : fuzz_ldflags,
    c_args : [vmaf_cflags_common, compat_cflags, '-D_GNU_SOURCE'],
    dependencies : fuzz_deps,
)
