// line_numbers.h - the files in a prompt without their line numbers. Agents' tools show a file as "     1\tint x;"
// (cat -n), "     1→int x;", "1: int x;" or "   1 | int x;", and the model writes it back without the numbers. A copy
// from the prompt would then end at every line, so the front keeps such files a second time, without their numbers, for
// the drafts (nh/draft.h).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace fp4::text {

// A line's number: up to 16 spaces, 1 to 9 digits, then a tab, an arrow, ":" or "|" (" |" too). One space after ":" and
// "|" belongs to it.
struct LineNumber {
    int64_t number = 0;
    int mark = 0;        // 1 tab, 2 arrow, 3 colon, 4 bar; 0: the line has no number
    size_t length = 0;   // its bytes, all before the line's own text
};

inline LineNumber line_number(std::string_view line) {
    LineNumber r;
    size_t i = 0;
    while (i < line.size() && i < 16 && line[i] == ' ') ++i;
    const size_t first = i;
    while (i < line.size() && i < first + 10 && line[i] >= '0' && line[i] <= '9') r.number = r.number * 10 + (line[i++] - '0');
    if (i == first || i == first + 10) return {};
    if (line.substr(i, 2) == " |") ++i;
    constexpr std::string_view kMarks[] = {"\t", "\xE2\x86\x92", ":", "|"};
    for (int m = 0; m < 4; ++m) {
        if (!line.substr(i).starts_with(kMarks[m])) continue;
        i += kMarks[m].size();
        if (m >= 2 && i < line.size() && line[i] == ' ') ++i;
        r.mark = m + 1, r.length = i;
        return r;
    }
    return {};
}

// Every run of two or more lines numbered n, n + 1, n + 2, ... in one style, without the numbers, in the text's order.
inline std::vector<std::string> without_line_numbers(std::string_view text) {
    std::vector<std::string> runs;
    std::string run;
    int lines = 0;
    LineNumber last;
    const auto close = [&] {
        if (lines > 1) runs.push_back(std::move(run));
        run.clear(), lines = 0;
    };
    while (!text.empty()) {
        const std::string_view line = text.substr(0, std::min(text.find('\n'), text.size() - 1) + 1);
        text.remove_prefix(line.size());
        const LineNumber n = line_number(line);
        if (lines > 0 && (n.mark != last.mark || n.number != last.number + 1)) close();
        if (n.mark == 0) continue;
        run += line.substr(n.length);
        last = n, ++lines;
    }
    close();
    return runs;
}

}  // namespace fp4::text
