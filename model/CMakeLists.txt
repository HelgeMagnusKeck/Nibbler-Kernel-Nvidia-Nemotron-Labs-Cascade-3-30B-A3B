# The checkpoint's tensors by name, from the headers of its safetensors files. Standard library, the system's file
# calls and nib_json only.
add_library(cascade3_model STATIC safetensors.cpp model.h)
target_link_libraries(cascade3_model PUBLIC nib_json nib_api)
