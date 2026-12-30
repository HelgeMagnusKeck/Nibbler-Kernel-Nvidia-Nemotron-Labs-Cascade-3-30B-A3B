# nh/engine - fp4::Engine (engine/engine_api.h) on nh::Model: the request loop, the conversation cache, the requests'
# rules (grammar, call names) and the memory plan.
# The rules and the host tier's books: no CUDA calls, so tests/nh/engine links them alone.
add_library(cascade3_nh_rules STATIC constraint.cpp constraint.h host_tier.h)
target_link_libraries(cascade3_nh_rules PUBLIC cascade3_chat nib_api CUDA::cudart_static)

add_library(cascade3_nh_engine STATIC engine.cpp plan.cpp setup.h)
target_link_libraries(cascade3_nh_engine PUBLIC cascade3_nh cascade3_nh_rules cascade3_engine nib_json)
