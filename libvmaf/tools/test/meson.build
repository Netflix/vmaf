if get_option('enable_cuda')
    test_vmaf_cuda_gpumask = find_program('test_vmaf_cuda_gpumask.sh')
    test('test_vmaf_cuda_gpumask', test_vmaf_cuda_gpumask)
endif

if host_machine.system() != 'windows'
    test_vmaf_error_exits = find_program('test_vmaf_error_exits.sh')
    test('test_vmaf_error_exits', test_vmaf_error_exits, args : [vmaf])
endif
