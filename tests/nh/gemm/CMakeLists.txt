# tests/nh/gemm - cascade3_nh_gemm: the correctness test against a CPU double sum (cascade3_nh_gemm_tests), the speed per shape
# (cascade3_nh_gemm_bench) and the tensor-core ceiling of this GPU (cascade3_nh_mma_peak). Test data via cascade3_nh's R8 conversions.
add_executable(cascade3_nh_gemm_tests gemm_tests.cu)
target_link_libraries(cascade3_nh_gemm_tests PRIVATE cascade3_nh_gemm cascade3_nh)
add_executable(cascade3_nh_gemm_bench gemm_bench.cu)
target_link_libraries(cascade3_nh_gemm_bench PRIVATE cascade3_nh_gemm cascade3_nh)
add_executable(cascade3_nh_mma_peak mma_peak.cu)
if(CASCADE3_MACHINE STREQUAL "n1x")
    add_executable(cascade3_nh_gemm_forms gemm_forms.cu)
    target_link_libraries(cascade3_nh_gemm_forms PRIVATE cascade3_nh_gemm)
endif()
