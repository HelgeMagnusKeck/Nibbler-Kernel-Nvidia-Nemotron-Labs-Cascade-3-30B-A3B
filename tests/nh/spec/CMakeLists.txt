# tests/nh/spec - nh_spec_tests: speculation (Model::verify) against plain greedy decoding on the checkpoint: prompt
# lookup drafts (Drafter), then wrong drafts of every length 1..7 (a rollback at every kept count).
# nh_slots_tests: sequences written together (Model::batch) against the same ones written alone.
add_executable(cascade3_nh_spec_tests spec_tests.cpp)
target_link_libraries(cascade3_nh_spec_tests PRIVATE cascade3_nh)
add_executable(cascade3_nh_slots_tests slots_tests.cpp)
target_link_libraries(cascade3_nh_slots_tests PRIVATE cascade3_nh)
