# The tokenizer: Cascade-3's byte-level BPE as tokenizer.json defines it (the pre-split pattern, merges in token-id
# order, added tokens), decoding and a UTF-8 stream for generated tokens. The UTF-8 checks come from the SDK (nib_text).
add_library(cascade3_text STATIC
    tokenizer.cpp
    bpe.cpp
    tokenizer.h
    split.h
    line_numbers.h
    unicode_tables.inc
)
target_link_libraries(cascade3_text PUBLIC nib_text)
