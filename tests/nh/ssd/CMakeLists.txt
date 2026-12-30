# tests/nh/ssd - the prompt path's chunked Mamba scan (mamba_ssd_rows) against the row scan (mamba_scan_rows_dt).
add_executable(cascade3_nh_ssd_tests ssd_tests.cu)
target_link_libraries(cascade3_nh_ssd_tests PRIVATE cascade3_nh)
