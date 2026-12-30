# nh/fattn - causal attention of the prompt path (flash attention, mma.sync FP16 with FP32 sums) and the KV
# append of a prompt chunk, for Nemotron-H's 6 attention layers.
add_library(cascade3_nh_fattn STATIC fattn.h fattn.cu)
target_link_libraries(cascade3_nh_fattn PUBLIC CUDA::cudart_static)
