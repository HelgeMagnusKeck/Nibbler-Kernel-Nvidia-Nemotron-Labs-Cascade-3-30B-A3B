# nh - Nemotron-H (Cascade-3): the 4-bit format R8 (quant.h), the cores' expert products, the decode kernels, loading and
# the decode graph.
# The cores' expert products are AVX-VNNI; the N1X holds every expert on the GPU (machine.h).
if(CASCADE3_MACHINE STREQUAL "n1x")
    set(FP4_NH_CORES cpu_moe_none.cpp step.h step.cuh step.cu rows.h rows.cu)   # and the steps of 1 to 8 rows as PDL chains
    # machine.h kRowSteps; their blocks take 64 KB of shared memory, the laptop's GPU has 48
    set(FP4_NH_VERIFY verify.cu slots.h slots.cu batch.h batch.cpp dflash/many_k.h dflash/many.cu dflash/screen_k.h dflash/screen.cu kv_memory.h kv_memory.cpp)
    # a file as a constant: dflash/screen_k.h
    set(directions ${CMAKE_CURRENT_SOURCE_DIR}/dflash/head_directions.bin)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${directions})
    file(READ ${directions} hex HEX)
    string(REGEX REPLACE "(..)(..)(..)(..)(..)(..)(..)(..)" "0x\\8\\7\\6\\5\\4\\3\\2\\1,\n" hex "${hex}")
    file(CONFIGURE OUTPUT head_directions.cpp CONTENT "#include \"nh/dflash/screen_k.h\"\nconst uint64_t fp4::nh::df::kHeadDirections[] = {\n${hex}};\n" @ONLY)
    list(APPEND FP4_NH_VERIFY ${CMAKE_CURRENT_BINARY_DIR}/head_directions.cpp)
else()
    set(FP4_NH_CORES cpu_moe.cpp)
    if(NOT MSVC AND CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")
        # MSVC takes these intrinsics as they are. -O3 unrolls and -fno-math-errno makes lrintf one instruction, as
        # /O2 does; neither changes a rounding.
        set_source_files_properties(cpu_moe.cpp PROPERTIES COMPILE_OPTIONS "-mavxvnni;-O3;-fno-math-errno")
    endif()
endif()
add_library(cascade3_nh STATIC
    nh.h
    machine.h
    quant.h
    quant.cpp
    cpu_moe.h
    ${FP4_NH_CORES}
    kernels.h
    kernels.cu
    pdl.cuh
    prefill.h
    prefill.cu
    prefill_run.h
    prefill_run.cpp
    verify.h
    ${FP4_NH_VERIFY}
    warm.h
    warm.cu
    draft.h
    dflash/dflash.h
    dflash/dflash.cpp
    dflash/dflash_k.h
    dflash/dflash.cuh
    dflash/dflash.cu
    dflash/share.h
    share_rows.h
    routing_counts.h
    model.h
    model.cpp
)
target_link_libraries(cascade3_nh PUBLIC cascade3_model cascade3_engine cascade3_nh_gemm cascade3_nh_fattn cascade3_nh_sample CUDA::cudart_static)
target_compile_definitions(cascade3_nh PRIVATE FP4_NH_PREFILL)
