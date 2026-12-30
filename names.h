// names.h - the server's SDK under this kernel's own names: gpu, json and sys as if they were ours, one Result and one
// Error, and the macros that pass an error on. Included before an SDK header by every file that uses one.
#pragma once

namespace nibbler {   // so that a file may include this before the SDK's own headers
namespace gpu {}
namespace json {}
namespace sys {}
}  // namespace nibbler

namespace fp4 {
namespace json = nibbler::json;
namespace gpu {
using namespace nibbler::gpu;
}
namespace sys {   // sys/linux.h adds to it
using namespace nibbler::sys;
}
}  // namespace fp4

#ifndef __CUDACC__   // device code uses no Result
#include "sdk/api/result.h"

namespace fp4 {
using nibbler::Error;
using nibbler::fail;
using nibbler::fail_with;
using nibbler::Fault;
using nibbler::Result;
}  // namespace fp4

#define FP4_TRY(expr) NIBBLER_TRY(expr)
#endif
