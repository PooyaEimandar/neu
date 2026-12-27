find_package(Threads REQUIRED)

neu_module(base
  # Linux keeps the C library's math functions in a library of their own.
  DEPENDS Threads::Threads $<$<PLATFORM_ID:Linux>:m>
  SOURCES
    base.c
    crc32.c
    file.c
    half.c
    mem.c
    number.c
    pack.c
    parallel.c
    planes.c
    tag.c
    text.c
)
target_compile_definitions(neu_base PUBLIC NEU_VERSION="${NEU_VERSION}")
