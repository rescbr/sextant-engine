# --- I/O access layer (sextant::io) -------------------------------------------
# Pure: no spdlog / nsync. `sextant_lib` links it; see docs/io-access-layer.md.
io_sources = [
    'io_error.cpp',
    'aligned_alloc.cpp',
    'buffer.cpp',
    'buffer_pool.cpp',
    'unit_detect.cpp',
    'direct_file.cpp',
    'scheduler.cpp',
    'engine_sync.cpp',
    'write_seq.cpp',
    'io_stats.cpp',
    'zfs_iostats.cpp',
]

# ZFS recordsize detection needs the OpenZFS uapi header (<sys/zfs_ioctl.h>,
# shipped with the zfs userland headers) and libnvpair to unpack the
# properties nvlist. Without both, the ZFS unit falls back to
# IoConfig::zfs_default_unit (1 MiB) unless the caller overrides it.
zfs_ioctl_header = ''
if host_machine.system() == 'linux'
    foreach h : ['sys/zfs_ioctl.h', 'zfs_ioctl.h']
        if zfs_ioctl_header == '' and cpp.has_header(h)
            zfs_ioctl_header = h
        endif
    endforeach
endif
zfs_ioctl_ok = false
nvpair_dep = dependency('', required: false)
if zfs_ioctl_header != ''
    nvpair_lib = cpp.find_library('nvpair', required: false)
    if nvpair_lib.found()
        nvpair_dep = nvpair_lib
        zfs_ioctl_ok = cpp.has_function('nvlist_unpack',
            prefix: '#include <' + zfs_ioctl_header + '>', dependencies: nvpair_dep)
    endif
endif
io_config = configuration_data()
if zfs_ioctl_ok
    io_config.set('SEXTANT_IO_HAVE_ZFS_IOCTL', 1)
    io_config.set_quoted('SEXTANT_IO_ZFS_IOCTL_HEADER', '<' + zfs_ioctl_header + '>')
else
    io_config.set('SEXTANT_IO_HAVE_ZFS_IOCTL', 0)
    io_config.set_quoted('SEXTANT_IO_ZFS_IOCTL_HEADER', '')
endif
message('ZFS recordsize ioctl (src/io): ' + (zfs_ioctl_ok ? 'enabled via ' + zfs_ioctl_header : 'disabled - ZFS unit falls back to IoConfig::zfs_default_unit'))
io_build_config = configure_file(
    input: 'io_build_config.hpp.in',
    output: 'io_build_config.hpp',
    configuration: io_config,
)

sextant_io_lib = static_library('sextant_io',
    io_sources,
    include_directories: [engine_inc, src_inc, include_directories('.')],
    dependencies: [nvpair_dep],
    install: false,
)

sextant_io_dep = declare_dependency(
    link_with: sextant_io_lib,
    include_directories: [src_inc],
    dependencies: [nvpair_dep],
)
