#include "utils/grouped_layout.hpp"
#include <cassert>
#include <iostream>

using namespace deep_gemm::grouped;

void rejects(auto fn, const std::string& message) {
    try {
        fn();
        assert(false);
    } catch (const std::invalid_argument& e) {
        std::cout << e.what() << '\n';
        assert(std::string(e.what()).find(message) != std::string::npos);
    }
}

int main() {
    using Ends = std::vector<int32_t>;
    auto invalid = [](Ends ends, int64_t capacity, const std::string& why) {
        rejects([&] { validate_layout(ends, capacity, 256); }, why);
    };
    invalid({512, 256}, 768, "group 1: start=512, end=256");
    invalid({33, 53}, 512, "group 1: start=256, end=53");
    invalid({-1}, 256, "group 0: start=0, end=-1");
    invalid({256, 513}, 512, "group 1: start=256, end=513");
    invalid({33, 309}, 309, "group 1: start=256, end=309");
    invalid({}, 0, "positive");
    rejects([] { make_layout({}, 256); }, "positive");
    rejects([] { make_layout({1}, 0); }, "positive");
    rejects([] { make_layout({-1}, 256); }, "group 0");
    rejects([] { make_layout({1, INT64_MAX}, 256); }, "group 1");
    rejects([] { make_layout({INT32_MAX, 0}, 256); }, "group 1");
    auto [cap, ends] = make_layout({INT32_MAX}, 256);
    assert(cap == 2147483648LL && ends == Ends{INT32_MAX});
    validate_layout(ends, cap, 256);
    assert(make_layout({300, 0, 17}, 256).second == Ends({300, 512, 529}));
    assert(make_layout({33, 53}, 256).second == Ends({33, 309}));
    assert(make_layout({512, 256, 768}, 256).second == Ends({512, 768, 1536}));
    int count = 0;
    for (int a : {64, 128, 256, 512}) {
        for (int x = 0; x <= 513; ++x) {
            for (int y : {0, 1, a - 1, a, a + 1}) {
                auto [capacity, layout] = make_layout({x, 0, y}, a);
                const int base = x + (a - x % a) % a;
                assert(layout == Ends({x, base, base + y}));
                assert(capacity == base + y + (a - y % a) % a);
                validate_layout({layout.data(), layout.size()}, capacity, a);
                ++count;
            }
        }
    }
    std::cout << count << " layouts, int32 boundaries and 11 rejection cases PASS\n";
}
