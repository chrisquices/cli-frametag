#pragma once
#include <functional>
#include <nlohmann/json.hpp>
#include <stop_token>
#include <string>
#include <string_view>

namespace cli_contract { struct Input; }

namespace frametag::mcp {
struct Call {
    std::stop_token stop;
    std::function<void(int)> progress;
    std::string cursor;
    nlohmann::ordered_json response;
};

using Tag = std::function<int(const cli_contract::Input&, Call&)>;
int serve(int idleSeconds, void (*write)(std::string_view), Tag tag, std::function<void()> unload);
}
