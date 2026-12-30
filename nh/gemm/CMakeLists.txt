# nh/gemm - the prompt path's (prefill) matrix product for 4-bit R8 weights: many token rows times one R8 matrix
# and the grouped form for the routed experts, FP16 activations on the tensor cores (gemm.h).
set(FP4_NH_GEMM gemm.h tile.cuh gemm.cu)
if(CASCADE3_MACHINE STREQUAL "n1x")   # the 4-bit tensor instruction with block scales
    list(APPEND FP4_NH_GEMM gemm_n4.h n4.cuh gemm_n4.cu)
else()   # products in 8-bit whole numbers
    list(APPEND FP4_NH_GEMM gemm_i8.h gemm_i8.cu)
endif()
add_library(cascade3_nh_gemm STATIC ${FP4_NH_GEMM})
target_link_libraries(cascade3_nh_gemm PUBLIC CUDA::cudart_static)
