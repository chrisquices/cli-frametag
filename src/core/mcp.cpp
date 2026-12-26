#include "mcp.hpp"
#include "contract.hpp"
#include <array>
#include <condition_variable>
#include <filesystem>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <set>
#include <thread>

namespace frametag::mcp {
namespace {
using Json=nlohmann::ordered_json;
using namespace std::chrono;

Json toolDefinition() {
    const auto contract=Json::parse(cli_contract::describe);
    const auto& metadata=contract.at("metadata");
    const auto command=contract.at("commands").at("run").at("command").get<std::string>();
    Json required, properties=Json::object();
    for (const auto& form:contract.at("forms")) {
        const auto& names=form.at("required-options");
        if (std::find(names.begin(),names.end(),"worker")==names.end()) required=names;
    }
    for (const auto& field:contract.at("options")) {
        const auto name=field.at("name").get<std::string>();
        if (std::find(required.begin(),required.end(),name)==required.end()) continue;
        auto& property=properties[name];
        for (auto key:{"type","description","minimum","maximum"})
            if (field.contains(key)) property[key]=field.at(key);
        if (field.contains("allowed-values")) property["enum"]=field.at("allowed-values");
        if (property.at("type")=="string") property["minLength"]=1;
    }
    properties["cursor"]={{"type","string"},{"minLength",1},
        {"description","For the next 25 files, repeat the folder call with the previous result.next_cursor. Omit on the first call."}};
    return {{"name",std::filesystem::path(command).filename().string()},
            {"title",metadata.at("title")},{"description",metadata.at("description")},
            {"inputSchema",{{"type","object"},{"properties",properties},{"required",required},{"additionalProperties",false}}},
            {"annotations",{{"readOnlyHint",true},{"openWorldHint",false}}}};
}

Json toolResult(Json body, bool failed) {
    auto text=body.dump(-1,' ',false,Json::error_handler_t::replace);
    return {{"content",Json::array({{{"type","text"},{"text",std::move(text)}}})},
            {"structuredContent",std::move(body)},{"isError",failed}};
}

Json failure(const char* id,const std::string& message) {
    return toolResult({{"result",nullptr},{"error",{{"id",id},{"message",message}}}},true);
}

struct Job {
    Json id, token;
    nlohmann::json arguments;
    std::stop_source cancel;
};

bool identifier(const Json& id) {
    return id.is_string() || id.is_number_integer();
}

Json parseMessage(std::string_view line) {
    if (line.find('\0')!=line.npos) return Json::value_t::discarded;
    std::vector<std::set<std::string>> keys;
    auto check=[&](int depth,Json::parse_event_t event,Json& value) {
        if (depth>64) throw std::invalid_argument("Request exceeds the nesting limit.");
        if (event==Json::parse_event_t::object_start) keys.emplace_back();
        if (event==Json::parse_event_t::key && !keys.back().insert(value.get<std::string>()).second)
            throw std::invalid_argument("Duplicate JSON key.");
        if (event==Json::parse_event_t::object_end) keys.pop_back();
        return true;
    };
    return Json::parse(line,check,false);
}
}

int serve(int idleSeconds, void (*write)(std::string_view), Tag tag, std::function<void()> unload) {
    const auto tool=toolDefinition();
    std::mutex mutex;
    std::condition_variable_any wake;
    std::optional<Job> active;

    // Both the request loop and the tagging thread write whole messages under the same lock.
    auto send=[&](Json message) {
        message["jsonrpc"]="2.0";
        write(message.dump(-1,' ',false,Json::error_handler_t::replace)+"\n");
    };
    auto reply=[&](const Json& id,Json result) {
        send({{"id",id},{"result",std::move(result)}});
    };
    auto error=[&](const Json& id,int code,const char* message) {
        send({{"id",id},{"error",{{"code",code},{"message",message}}}});
    };

    auto execute=[&](Job& job) -> Json {
        int last=-1;
        auto progress=[&](int percent) {
            if (job.token.is_null() || percent<=last) return;
            std::lock_guard lock(mutex);
            if (job.cancel.stop_requested()) return;
            last=percent;
            send({{"method","notifications/progress"},
                  {"params",{{"progressToken",job.token},{"progress",percent},{"total",100}}}});
        };
        Call call{job.cancel.get_token(),progress,{},{}};
        try {
            auto& args=job.arguments;
            if (args.contains("cursor")) {
                if (!args.at("cursor").is_string() || args.at("cursor")=="")
                    return failure("invalid-options","Expected a nonempty folder cursor.");
                call.cursor=args.at("cursor").get<std::string>();
                args.erase("cursor");
            }
            const int status=cli_contract::worker::with_options(args,[&](auto& task) {
                task.validate();
                progress(0);
                return tag(cli_contract::Input{task.values},call);
            });
            if (!status) progress(100);
            return toolResult(std::move(call.response),status!=0);
        } catch (const cli_contract::detail::OptionError& e) {
            return failure("invalid-options",e.what());
        } catch (const std::invalid_argument& e) {
            return failure("invalid-options",e.what());
        } catch (const std::exception& e) {
            return failure("runtime-error",e.what());
        }
    };

    // Only this thread touches model sessions. A timeout releases them, never the connection.
    std::jthread worker([&](std::stop_token closing) {
        std::unique_lock lock(mutex);
        auto pending=[&] { return active.has_value(); };
        while (wake.wait(lock,closing,pending) && !closing.stop_requested()) {
            lock.unlock();
            Json result;
            {
                std::stop_callback shutdown(closing,[&] { active->cancel.request_stop(); });
                result=execute(*active);
                if (!idleSeconds) unload();
            }
            lock.lock();
            if (!active->cancel.stop_requested()) reply(active->id,std::move(result));
            active.reset();
            if (idleSeconds && !wake.wait_for(lock,closing,seconds(idleSeconds),pending)) {
                lock.unlock();
                unload();
                lock.lock();
            }
        }
    });

    enum class State { start, initializing, ready } state=State::start;
    auto handle=[&](const Json& request) {
        if (request.is_discarded()) return error(nullptr,-32700,"Parse error.");
        if (!request.is_object() || !request.contains("method") || !request.at("method").is_string() ||
            !request.contains("jsonrpc") || request.at("jsonrpc")!="2.0")
            return error(nullptr,-32600,"Invalid JSON-RPC request.");
        const auto& method=request.at("method");
        const auto params=request.value("params",Json::object());
        if (!request.contains("id")) {
            if (method=="notifications/initialized" && state==State::initializing) state=State::ready;
            if (method=="notifications/cancelled" && active && params.contains("requestId") &&
                params.at("requestId")==active->id) active->cancel.request_stop();
            return;
        }
        const auto& id=request.at("id");
        if (!identifier(id)) return error(nullptr,-32600,"Invalid request ID.");
        if (!params.is_object()) return error(id,-32602,"Expected an object for params.");
        if (method=="ping") return reply(id,Json::object());
        if (method=="initialize") {
            if (state!=State::start) return error(id,-32600,"Already initialized.");
            if (!params.contains("protocolVersion") || !params.at("protocolVersion").is_string())
                return error(id,-32602,"Missing protocol version.");
            auto version=params.at("protocolVersion");
            if (version!="2025-06-18" && version!="2025-03-26" && version!="2024-11-05")
                version="2025-11-25";
            state=State::initializing;
            return reply(id,{{"protocolVersion",version},{"capabilities",{{"tools",Json::object()}}},
                             {"serverInfo",{{"name",tool.at("name")},{"version","local"}}}});
        }
        if (state!=State::ready) return error(id,-32002,"Initialize the server first.");
        if (method=="tools/list") return reply(id,{{"tools",Json::array({tool})}});
        if (method=="resources/list") return reply(id,{{"resources",Json::array()}});
        if (method=="resources/templates/list") return reply(id,{{"resourceTemplates",Json::array()}});
        if (method!="tools/call") return error(id,-32601,"Method not found.");
        if (!params.contains("name") || params.at("name")!=tool.at("name"))
            return error(id,-32602,"Unknown tool.");
        if (active) return reply(id,failure("busy","FrameTag is already processing a call."));
        if (!params.contains("arguments") || !params.at("arguments").is_object())
            return error(id,-32602,"Expected an arguments object.");
        Json token=nullptr;
        if (params.contains("_meta") && params.at("_meta").contains("progressToken")) {
            token=params.at("_meta").at("progressToken");
            if (!identifier(token)) return error(id,-32602,"Invalid progress token.");
        }
        active.emplace(Job{id,token,params.at("arguments"),{}});
        wake.notify_one();
    };

    // Match the worker's 64 KiB line limit and recover at the next message boundary.
    std::array<char,65537> line;
    for (;;) {
        std::cin.getline(line.data(),line.size());
        if (std::cin.bad()) return 1;
        if (std::cin.eof() && !std::cin.gcount()) return 0;
        if (std::cin.fail()) {
            std::cin.clear();
            std::cin.ignore(std::numeric_limits<std::streamsize>::max(),'\n');
            std::lock_guard lock(mutex);
            error(nullptr,-32600,"MCP request exceeds 64 KiB.");
            continue;
        }
        try {
            const auto length=std::cin.gcount()-(std::cin.eof()?0:1);
            const auto request=parseMessage({line.data(),static_cast<size_t>(length)});
            std::lock_guard lock(mutex);
            handle(request);
        } catch (const std::invalid_argument& e) {
            std::lock_guard lock(mutex);
            error(nullptr,-32600,e.what());
        }
    }
}
}
