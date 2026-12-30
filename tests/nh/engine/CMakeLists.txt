# nh_rules_tests: a request's rules (grammar, call names, one call), the redraw from the allowed tokens and the host
# tier's books, on made-up models. The grammars come from the server's own compiler. No model but its tokenizer, no GPU.
add_executable(cascade3_nh_rules_tests rules_tests.cpp)
target_link_libraries(cascade3_nh_rules_tests PRIVATE cascade3_kernel_parts nib_grammar)
