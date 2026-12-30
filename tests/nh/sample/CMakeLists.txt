# tests/nh/sample - nh_sample_tests: nh/sample against CPU references (greedy, draw frequencies, penalties,
# logprobs, the prompt rule, seeds), then microseconds per call inside a CUDA graph of 100 calls.
add_executable(cascade3_nh_sample_tests sample_tests.cu)
target_link_libraries(cascade3_nh_sample_tests PRIVATE cascade3_nh_sample)
