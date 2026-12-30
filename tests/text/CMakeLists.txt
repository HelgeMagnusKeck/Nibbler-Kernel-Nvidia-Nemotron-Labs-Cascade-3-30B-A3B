# text_tests: the tokenizer against the Hugging Face tokenizers library's ids (golden.bin, written by make_golden.py),
# round trips, the UTF-8 stream, random bytes, the added tokens and speed.
add_executable(cascade3_text_tests
    text_tests.cpp
    reference_goldens.cpp
    properties.cpp
    speed.cpp
    check.h
)
target_link_libraries(cascade3_text_tests PRIVATE cascade3_text)
target_compile_definitions(cascade3_text_tests PRIVATE FP4_REPO_DIR="${CASCADE3_DIR}")
