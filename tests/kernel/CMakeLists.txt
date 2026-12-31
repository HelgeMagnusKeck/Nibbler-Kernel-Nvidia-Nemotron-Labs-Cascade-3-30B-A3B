# What faces the server (kernel/), as a library: the tests see the classes behind the kernel file's one function.
add_library(cascade3_kernel_parts STATIC ../../kernel/kernel.cpp ../../kernel/settings.cpp ../../kernel/front.cpp
            ../../kernel/engine.cpp)
target_link_libraries(cascade3_kernel_parts PUBLIC cascade3_nh_engine nib_kernel)

# kernel_tests: the GPUs and folders it accepts, the options, prompts with forced calls and those of tests/chat/cases.json,
# replies as the server's events. No GPU; needs the model's configuration and tokenizer.
# reopen_tests: the engine behind the interface: loaded, unloaded and loaded again in one process it writes the same
# tokens, and what a request asks for arrives (a cancel, the end of a call, a grammar, two requests at once). GPU.
foreach(name kernel_tests reopen_tests)
    add_executable(cascade3_${name} ${name}.cpp)
    target_link_libraries(cascade3_${name} PRIVATE cascade3_kernel_parts nib_grammar)
    target_compile_definitions(cascade3_${name} PRIVATE CASCADE3_TESTS="${CASCADE3_DIR}/tests/")
endforeach()

# train_data: no test: writes replies to many requests, several at once, and what a draft model reads of the model on
# them: the data to train one with. GPU.
add_executable(cascade3_train_data train_data.cpp)
target_link_libraries(cascade3_train_data PRIVATE cascade3_kernel_parts nib_grammar)
