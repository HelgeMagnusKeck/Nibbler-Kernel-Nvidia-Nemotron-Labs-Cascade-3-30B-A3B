# nh_cores_tests: the cores' expert formats and products (nh/cpu_moe) on made-up weights. No model, no GPU.
add_executable(cascade3_nh_cores_tests cores_tests.cpp)
target_link_libraries(cascade3_nh_cores_tests PRIVATE cascade3_nh)
