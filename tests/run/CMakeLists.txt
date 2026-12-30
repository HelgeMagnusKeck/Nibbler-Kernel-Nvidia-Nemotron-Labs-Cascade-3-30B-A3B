# cascade3_nh_run: the model on the command line - token ids in, the written ones and the timing out, and the profile of
# a step by stage. Loads the model.
add_executable(cascade3_nh_run run.cpp)
target_link_libraries(cascade3_nh_run PRIVATE cascade3_nh)
