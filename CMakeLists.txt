# The kernel for Nemotron-Labs-Cascade-3 30B A3B. Built as part of Nibbler, from kernels/<this folder> (its
# docs/write-a-kernel.md). Every folder is a library; #include paths start here.
#
# The processor it is built for decides the machine, and with it the code (nh/machine.h):
#   Arm   the RTX Spark N1X and the DGX Spark's GB10 (compute capability 12.1, 48 SMs, one memory for GPU and
#         processor): every expert is on the GPU.
#   x64   the RTX 4070 Laptop GPU (compute capability 8.9, 36 SMs, 8 GB) beside a processor with AVX-VNNI: the experts
#         the GPU has no room for run on the cores or are copied over PCIe.
#
# The tests are not part of the default build: the target cascade3_tests builds them all.
nibbler_needs_cuda()
set(CASCADE3_DIR ${CMAKE_CURRENT_SOURCE_DIR})
if(NIBBLER_X64)
    set(CASCADE3_MACHINE rtx4070)
    set(CMAKE_CUDA_ARCHITECTURES "89-real")
else()
    set(CASCADE3_MACHINE n1x)
    set(CMAKE_CUDA_ARCHITECTURES "121a-real")
    add_compile_definitions(CASCADE3_N1X)
endif()
include_directories(BEFORE ${CASCADE3_DIR})

foreach(part text chat model engine nh/sample nh/fattn nh/gemm nh nh/engine)
    add_subdirectory(${part})
endforeach()

set(tests "")
set(machine_tests "")
if(NIBBLER_X64)
    set(machine_tests nh/cores)
endif()
foreach(part run kernel text chat ${machine_tests} nh/dflash nh/engine nh/fattn nh/gemm nh/sample nh/spec nh/ssd nh/step)
    add_subdirectory(tests/${part} EXCLUDE_FROM_ALL)
    get_property(found DIRECTORY tests/${part} PROPERTY BUILDSYSTEM_TARGETS)
    list(APPEND tests ${found})
endforeach()
add_custom_target(cascade3_tests DEPENDS ${tests})

# The version in the server's status; asked again after every commit.
execute_process(COMMAND git -C ${CASCADE3_DIR} rev-parse --short HEAD
                OUTPUT_VARIABLE commit OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE failed)
if(NOT failed)
    execute_process(COMMAND git -C ${CASCADE3_DIR} rev-parse --path-format=absolute --git-path logs/HEAD
                    OUTPUT_VARIABLE log OUTPUT_STRIP_TRAILING_WHITESPACE)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${log})
endif()

nibbler_kernel(cascade3
    SOURCES kernel/kernel.cpp kernel/settings.cpp kernel/front.cpp kernel/engine.cpp
            kernel/settings.h kernel/front.h kernel/engine.h kernel/version.h
    LIBRARIES cascade3_nh_engine)
if(NOT failed)
    target_compile_definitions(kernel_cascade3 PRIVATE CASCADE3_COMMIT="${commit}")
endif()
