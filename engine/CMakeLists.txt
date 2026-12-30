# cascade3_engine: what the engine and the kernel's side facing the server share: the border between them (engine_api.h,
# constraint.h), where the library's lines go (log.h) and the advice about the GPU's memory share (memplan.h).
add_library(cascade3_engine STATIC log.cpp memplan.cpp log.h memplan.h engine_api.h constraint.h)
target_link_libraries(cascade3_engine PUBLIC nib_nvidia)
