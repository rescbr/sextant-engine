# gtest from WrapDB (meson wrap install gtest).
gtest_dep = dependency('gtest')
gtest_main_dep = dependency('gtest_main')

# third_party as is_system so its headers (ctpl/cmdline) don't trip -Werror.
test_inc = include_directories('../include', '../src', '../third_party',
    is_system: true)

test_sources = [
    'test_pq_quantizer.cpp',
    'test_prq_quantizer.cpp',
    'test_pq_fastscan.cpp',
    'test_pq4_kernel.cpp',
    'test_pq4_encoding.cpp',
    'test_fbin_source.cpp',
    'test_tree_phase0.cpp',
    'test_tree_phase1.cpp',
    'test_tree_estimator.cpp',
    'test_tree_filter.cpp',
    'test_fsck.cpp',
    'test_parquet_source.cpp',
    'test_quantizer_families.cpp',
    'test_pca_basis.cpp',
    'test_simd_x86.cpp',
    'test_leaf_cache.cpp',
    'test_batch_search.cpp',
    'test_cluster_stage.cpp',
    'test_refit_guard.cpp',
    'test_reencode_idempotency.cpp',
    'test_dots4_kernel.cpp',

]

foreach src : test_sources
    name = src.split('.')[0]
    exe = executable(name,
        src,
        dependencies: [sextant_dep, sextant_sources_dep, gtest_dep, gtest_main_dep],
        include_directories: [test_inc, sources_inc],
        cpp_args: ['-DSEXTANT_SOURCE_DIR="' + meson.source_root() + '"'],
    )
    # Slow suite under the sanitizer build (ASAN+UBSAN with
    # MALLOC_PERTURB_): test_quantizer_families needs ~533s on the x86
    # dev box (it passes well under 180s in release). Per-test override
    # so the full sanitizer suite passes in one pass; everything else
    # keeps the 180s bound that also covers slow ARM hardware.
    slow_timeout = {
        'test_quantizer_families': 2700,
    }
    test(name, exe, timeout: slow_timeout.get(name, 180),
         env: ['SEXTANT_TEST_DATA=' + meson.current_source_dir() / 'data',
               'SEXTANT_DATASETS=' + meson.current_source_dir() / '../datasets'])
endforeach

# Access layer (src/io): one suite per component, names mirror the files.
# O_DIRECT tests write temp files under this build directory (real FS); they
# skip with a message when no candidate directory accepts O_DIRECT (tmpfs).
io_test_sources = [
    'io/test_io_aligned_alloc.cpp',
    'io/test_io_buffer_pool.cpp',
    'io/test_io_scheduler.cpp',
    'io/test_io_unit_detect.cpp',
    'io/test_io_direct_file.cpp',
    'io/test_io_engine_sync.cpp',
    'io/test_io_write_seq.cpp',
    'io/test_io_io_stats.cpp',
    'io/test_io_zfs_iostats.cpp',
]
foreach src : io_test_sources
    name = src.split('/')[-1].split('.')[0]
    exe = executable(name,
        src,
        dependencies: [sextant_io_dep, gtest_dep, gtest_main_dep],
        include_directories: [test_inc, sources_inc],
    )
    test(name, exe, timeout: 180, env: ['SEXTANT_TEST_TMPDIR=' + meson.current_build_dir()])
endforeach

# test_capi links the C ABI shim library (sextant_c) on top of the engine.
test_capi_exe = executable('test_capi', 'test_capi.cpp',
    dependencies: [sextant_c_dep, sextant_sources_dep, gtest_dep, gtest_main_dep],
    include_directories: [test_inc, sources_inc],
    cpp_args: ['-DSEXTANT_SOURCE_DIR="' + meson.source_root() + '"'],
)
test('test_capi', test_capi_exe,
     timeout: 300,  # the forced-spill suite includes a 33k-row multi-chunk build
     env: ['SEXTANT_TEST_DATA=' + meson.current_source_dir() / 'data',
           'SEXTANT_DATASETS=' + meson.current_source_dir() / '../datasets'])

# test_capi_mutation links the C ABI shim (mutation surface).
test_capi_mut_exe = executable('test_capi_mutation', 'test_capi_mutation.cpp',
    dependencies: [sextant_c_dep, sextant_sources_dep, gtest_dep, gtest_main_dep],
    include_directories: [test_inc, sources_inc],
    cpp_args: ['-DSEXTANT_SOURCE_DIR="' + meson.source_root() + '"'],
)
test('test_capi_mutation', test_capi_mut_exe, timeout: 300,
     env: ['SEXTANT_TEST_DATA=' + meson.current_source_dir() / 'data',
           'SEXTANT_DATASETS=' + meson.current_source_dir() / '../datasets'])

# Install test data files (SIFTsmall etc.) so tests find them at runtime.
install_data('data/siftsmall_base.fbin', install_dir: 'sextant-test')
