# tests/nh/fattn: fattn_tests checks nh/fattn against a double reference (KV append, causal attention, key
# splits, both entry points); fattn_bench prints ms and TFLOPS per chunk size and context, FP32 and FP16 sums of P V in
# turns, with the GPU's mma peak for scale.
add_executable(cascade3_fattn_tests fattn_tests.cpp)
target_link_libraries(cascade3_fattn_tests PRIVATE cascade3_nh_fattn)
add_executable(cascade3_fattn_bench fattn_bench.cu)
target_link_libraries(cascade3_fattn_bench PRIVATE cascade3_nh_fattn)
# attn_dec_tests: the decode path's attention (nh attn_step) against a double reference; only where nh is built.
if(TARGET cascade3_nh)
    add_executable(cascade3_attn_dec_tests attn_dec_tests.cpp)
    target_link_libraries(cascade3_attn_dec_tests PRIVATE cascade3_nh)
endif()
