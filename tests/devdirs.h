// devdirs.h - where the tests and the command-line runner find the model files: NIBBLER_MODELS names a folder with
// cascade3-nvfp4/ (the checkpoint) and cascade3-dflash2/ (the drafter); NIBBLER_MODEL_DIR another checkpoint and
// NIBBLER_DRAFTER_DIR another drafter. The library reads none of them: a server names the folders in its settings.
// Standard library only, so CUDA test files can include it too.
#pragma once

#include <cstdlib>
#include <string>

namespace fp4::model {

// NIBBLER_MODELS + sub; `sub` alone when it is not set, so that an error names what is missing.
inline std::string dev_path(const char* sub) {
    const char* root = std::getenv("NIBBLER_MODELS");
    if (root == nullptr || *root == '\0') return sub;
    std::string s(root);
    if (s.back() != '/' && s.back() != '\\') s += '/';
    return s + sub;
}
inline std::string dev_dir(const char* variable, const char* sub) {
    const char* dir = std::getenv(variable);
    return dir != nullptr && *dir != '\0' ? std::string(dir) : dev_path(sub);
}
inline std::string dev_model_dir() { return dev_dir("NIBBLER_MODEL_DIR", "cascade3-nvfp4"); }
inline std::string dev_drafter_dir() { return dev_dir("NIBBLER_DRAFTER_DIR", "cascade3-dflash2"); }

}  // namespace fp4::model
