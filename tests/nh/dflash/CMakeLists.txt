# tests/nh/dflash - the DFlash 2 drafter (nh/dflash).
# nh_dflash_tests: alone, stored hidden states in, its drafts against the numpy reference (tests/reference/dflash2_golden.py).
# nh_dflash_spec_tests: with the model, its replies against plain decoding.
add_executable(cascade3_nh_dflash_tests dflash_tests.cpp)
target_link_libraries(cascade3_nh_dflash_tests PRIVATE cascade3_nh)
add_executable(cascade3_nh_dflash_spec_tests dflash_spec_tests.cpp)
target_link_libraries(cascade3_nh_dflash_spec_tests PRIVATE cascade3_nh)
