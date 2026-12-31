// devdirs.h - where the tests and the command-line runner find the model files: NIBBLER_MODELS names a folder with
// cascade3-nvfp4/ (the checkpoint), cascade3-dflash2/ and cascade3-dspark/ (the drafters); NIBBLER_MODEL_DIR names
// another checkpoint, NIBBLER_DRAFTER_DIR and NIBBLER_DSPARK_DIR other drafters. The library reads none of them: a server names the folders in its settings.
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
inline std::string dev_dspark_dir() { return dev_dir("NIBBLER_DSPARK_DIR", "cascade3-dspark"); }
// The tests of the loaded model with the option outputs-8bit (tests/run.py runs them both ways).
inline bool dev_outputs_8bit() { return std::getenv("CASCADE3_OUTPUTS_8BIT") != nullptr; }

}  // namespace fp4::model
