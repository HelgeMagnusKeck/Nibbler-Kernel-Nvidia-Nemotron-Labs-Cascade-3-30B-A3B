// version.h - this kernel's version: in the server's status.
#pragma once

#include <string_view>

namespace cascade3 {

inline constexpr std::string_view kVersion = "1.0.2";
#ifdef CASCADE3_COMMIT
inline constexpr std::string_view kCommit = CASCADE3_COMMIT;   // CMakeLists.txt asks git
#else
inline constexpr std::string_view kCommit = "";
#endif

}  // namespace cascade3
