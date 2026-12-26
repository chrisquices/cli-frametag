#include "contract.hpp"
#include "inference.hpp"
#include "mcp.hpp"
#include <algorithm>
#include <array>
#include <bitset>
#include <charconv>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <malloc/malloc.h>
#include <sstream>
#include <cerrno>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unistd.h>

namespace {
using namespace frametag;
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
constexpr std::array<std::string_view,6> categoryNames{
    "general","character","copyright","style","meta","rating"
};
using Categories=std::bitset<categoryNames.size()>;
struct Match {
    float score;
    size_t category;
};
using Tags=std::unordered_map<std::string,Match>;

struct Options {
    fs::path input;
    bool recursive;
    int threshold;
    Categories categories;
    bool grouped;
    bool gpu=false;

    int minimum(const Model& model) const {
        return model.family==Family::WD ? std::max(threshold,80) : threshold;
    }
};

size_t categoryIndex(std::string_view name) {
    return std::find(categoryNames.begin(),categoryNames.end(),name)-categoryNames.begin();
}

Categories parseCategories(std::string_view list) {
    Categories selected;
    if (list=="all") return selected.set();
    for (;;) {
        auto comma=list.find(',');
        auto name=list.substr(0,comma);
        if (name.empty()) throw std::invalid_argument("--categories needs a comma-separated list, e.g. general,character.");
        auto index=categoryIndex(name);
        if (index==categoryNames.size())
            throw std::invalid_argument("Unknown category '"+std::string(name)+"'. Use --help to list categories.");
        selected.set(index);
        if (comma==list.npos) return selected;
        list.remove_prefix(comma+1);
    }
}

Options options(const cli_contract::Input& input) {
    Options args{input.input(), input.recursive(),
                 static_cast<int>(input.threshold()), parseCategories(input.categories()), input.grouped()};
    if (const char* device=std::getenv("FRAMETAG_DEVICE")) {
        if (std::string_view(device)=="cpu") return args;
        if (std::string_view(device)!="gpu") throw std::invalid_argument("FRAMETAG_DEVICE must be cpu or gpu.");
        if (!hasGPU()) throw std::runtime_error("No Metal device. Use FRAMETAG_DEVICE=cpu.");
        args.gpu=true;
    } else {
        args.gpu=hasGPU();
    }
    return args;
}

void merge(const Model& model, const std::vector<float>& scores, const Options& args, Tags& tags) {
    Resource table(model.vocabulary);
    std::string_view rows(reinterpret_cast<const char*>(table.bytes.data()),table.bytes.size());
    const float threshold=args.minimum(model)/100.f;
    for (auto value:scores) {
        auto pos=rows.find('\n');
        if (pos==rows.npos) throw std::runtime_error("Truncated tag vocabulary. Rebuild with matching metadata.");
        auto row=rows.substr(0,pos);
        rows.remove_prefix(pos+1);
        if (value<threshold) continue;
        auto tab=row.find('\t');
        auto category=categoryIndex(row.substr(0,tab));
        if (tab==row.npos || category==categoryNames.size() || tab+1==row.size())
            throw std::runtime_error("Invalid tag vocabulary. Rebuild with matching category metadata.");
        if (!args.categories[category]) continue;
        auto name=row.substr(tab+1);
        auto [it,added]=tags.try_emplace(std::string(name),Match{value,category});
        if (!added) it->second.score=std::max(it->second.score,value);
    }
    if (!rows.empty()) throw std::runtime_error("Too many tags for this model. Check vocabulary version.");
}

struct Input {
    fs::path path;
    std::string error;
};

bool mediaFile(const fs::path& path) {
    static constexpr std::string_view extensions[]={
        ".jpg",".jpeg",".jpe",".jfif",".png",".webp",".heic",".heif",".avif",".tif",".tiff",".bmp",
        ".gif",".apng",".mp4",".mov",".m4v",".mkv",".webm",".avi",".ts",".m2ts",".mts",".mpeg",".mpg",
        ".ogv",".flv",".wmv",".3gp"
    };
    auto ext=path.extension().string();
    for (auto& c:ext) c=static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return std::find(std::begin(extensions),std::end(extensions),ext)!=std::end(extensions);
}

// Compare digit runs by value without converting arbitrarily long filenames to integers.
bool naturalLess(const Input& a, const Input& b) {
    std::string_view x=a.path.native(), y=b.path.native();
    constexpr std::string_view digits="0123456789";
    while (!x.empty() && !y.empty()) {
        if (digits.find(x.front())!=digits.npos && digits.find(y.front())!=digits.npos) {
            auto left=x.substr(0,x.find_first_not_of(digits));
            auto right=y.substr(0,y.find_first_not_of(digits));
            auto value=[](std::string_view n) {
                n.remove_prefix(std::min(n.find_first_not_of('0'),n.size()));
                return n;
            };
            auto l=value(left), r=value(right);
            if (l.size()!=r.size()) return l.size()<r.size();
            if (l!=r) return l<r;
            if (left.size()!=right.size()) return left.size()<right.size();
            x.remove_prefix(left.size());
            y.remove_prefix(right.size());
        } else {
            if (x.front()!=y.front()) return static_cast<unsigned char>(x.front())<static_cast<unsigned char>(y.front());
            x.remove_prefix(1);
            y.remove_prefix(1);
        }
    }
    return x.empty() && !y.empty();
}

void collect(const fs::path& dir, bool recursive, std::vector<Input>& inputs, std::stop_token stop) {
    std::error_code ec;
    fs::directory_iterator it(dir,ec), end;
    for (; !ec && it!=end && !stop.stop_requested(); it.increment(ec)) {
        const auto& path=it->path();
        if (path.filename().native().starts_with("._")) continue;  // AppleDouble metadata
        std::error_code error;
        const auto status=it->symlink_status(error);
        if (error) inputs.push_back({path,error.message()});
        else if (recursive && fs::is_directory(status)) collect(path,true,inputs,stop);
        else if (fs::is_regular_file(status) && mediaFile(path)) inputs.push_back({path,{}});
    }
    if (ec) inputs.push_back({dir,"Cannot list directory: "+ec.message()});
}

// Filenames and decoder errors can contain quotes and control characters.
void respond(std::string_view bytes) {
    if (cli_contract::worker::active())
        return cli_contract::worker::output(nlohmann::json::parse(bytes));
    const int destination=STDOUT_FILENO;
    while (!bytes.empty()) {
        auto n=::write(destination,bytes.data(),bytes.size());
        if (n<0 && errno==EINTR) continue;
        if (n<=0) throw std::runtime_error("Failed to write response. Check the output destination.");
        bytes.remove_prefix(n);
    }
}

void writeString(std::ostream& out, std::string_view value) {
    constexpr char hex[]="0123456789abcdef";
    out << '"';
    for (unsigned char c:value) {
        if (c=='"' || c=='\\') out << '\\' << c;
        else if (c<32) out << "\\u00" << hex[c/16] << hex[c%16];
        else out << c;
    }
    out << '"';
}

void printTags(std::ostream& out, const Tags& tags, const Options& args) {
    std::vector<std::pair<std::string_view,Match>> sorted(tags.begin(),tags.end());
    std::sort(sorted.begin(),sorted.end(),[](auto a,auto b){
        return a.second.score==b.second.score ? a.first<b.first : a.second.score>b.second.score;
    });
    auto writeScores=[&](std::optional<size_t> category) {
        out << '{';
        bool first=true;
        for (auto [key,match]:sorted) {
            if (category && match.category!=*category) continue;
            if (!first) out << ',';
            first=false;
            char score[32];
            auto [end,error]=std::to_chars(score,score+sizeof score,match.score);
            if (error!=std::errc{}) throw std::runtime_error("Could not format a tag score.");
            out << key << ':' << std::string_view(score,end-score);
        }
        out << '}';
    };
    out << "\"tags\":";
    if (args.grouped) {
        out << '{';
        bool first=true;
        for (size_t i=0; i<categoryNames.size(); ++i) {
            if (!args.categories[i]) continue;
            if (!first) out << ',';
            first=false;
            out << '"' << categoryNames[i] << "\":";
            writeScores(i);
        }
        out << '}';
    } else {
        writeScores(std::nullopt);
    }
}

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
}

std::optional<Image> openImage(const fs::path& path) {
    std::error_code ec;
    auto status=fs::status(path,ec);
    if (ec) throw std::runtime_error(ec.message());
    if (!fs::exists(status)) throw std::runtime_error("No such file or directory");
    if (!fs::is_regular_file(status)) throw std::runtime_error("Expected a regular file.");
    if (access(path.c_str(),R_OK)!=0)
        throw std::runtime_error("Cannot read this file. Check its permissions.");

    auto start=Clock::now();
    auto image=readImage(path);
    if (image) std::cerr << "Image • decode " << elapsed(start) << "s\n";
    return image;
}

struct Sessions {
    std::optional<Session> primary, secondary;

    void unload() {
        @autoreleasepool {
            primary.reset();
            secondary.reset();
        }
        // Return unused inference buffers to macOS while the MCP connection stays open.
        malloc_zone_pressure_relief(nullptr,0);
    }
};

class Tagger {
    const Options& args;
    Sessions& sessions;
    const bool directory;
    mcp::Call* call;
    const bool tty=isatty(STDERR_FILENO);

    struct TimedPrediction {
        Prediction result;
        double setup, seconds;
    };

    TimedPrediction predict(const Model& model, const Image& image, std::optional<double> timestamp) {
        auto& session = model.family == Family::WD ? sessions.secondary : sessions.primary;
        auto failure=[&](const char* cause) {
            session.reset();
            auto at=timestamp ? " at "+std::to_string(*timestamp)+"s" : "";
            return std::runtime_error(std::string(model.name)+(args.gpu?" (Metal + CPU)":" (CPU)")+
                                      " failed"+at+": "+cause);
        };
        try {
            if (stop.stop_requested()) throw std::runtime_error("Cancelled.");
            auto start=Clock::now();
            if (!session) session.emplace(model,args.gpu);
            auto setup=elapsed(start);
            auto result=session->predict(image,stop);
            return {std::move(result),setup,elapsed(start)};
        } catch (const std::bad_alloc&) {
            throw failure("Insufficient memory for one frame. Close other apps and retry.");
        } catch (const std::exception& e) {
            throw failure(e.what());
        }
    }

public:
    const std::stop_token stop;
    Tagger(const Options& args, Sessions& sessions, bool directory, mcp::Call* call)
        : args(args), sessions(sessions), directory(directory), call(call),
          stop(call ? call->stop : std::stop_token{}) {}

    void progress(int percent) const {
        if (call) call->progress(percent);
        else cli_contract::worker::progress(percent);
    }

    std::vector<float> infer(const Model& model, const Image& image, size_t index, size_t total,
                             std::optional<double> timestamp=std::nullopt) {
        if (tty) std::cerr << "\033[2K";
        std::cerr << index*100/total << "% ";
        std::cerr << "[" << index+1 << "/" << total << "] " << model.name << " at " << args.minimum(model) << "%";
        if (timestamp) std::cerr << " • " << *timestamp << "s";
        std::cerr << (args.gpu?" • Metal + CPU":" • CPU") << " …" << (tty?"\r":"\n");
        auto [result,setup,seconds]=predict(model,image,timestamp);
        if (total > 1 && !directory)
            progress(int((index+1)*99/total));
        if (tty) std::cerr << "\033[2K";
        std::cerr << (index+1)*100/total << "% [" << index+1 << "/" << total << "] "
                  << model.name << " • " << seconds
                  << "s (setup " << setup << "s, inference " << result.inferenceSeconds << "s)";
        if (result.inferenceSeconds>0) std::cerr << " • " << 1/result.inferenceSeconds << " frames/s";
        if (args.gpu) std::cerr << " • Metal " << result.dispatches << " projections, " << result.gpuSeconds << "s";
        std::cerr << '\n';
        return std::move(result.scores);
    }

    Tags video(const fs::path& path) {
        auto begin=Clock::now();
        std::cerr << "0% Scanning " << path.string() << " for distinct frames …\n";
        auto clip=readVideo(path,pixai.size,stop);
        if (clip.retried) std::cerr << "Seek failed. Scanned from the beginning.\n";
        if (clip.damaged) std::cerr << "Skipped damaged video packets or frames: " << clip.damaged << '\n';
        std::cerr << "Video " << clip.duration << "s • " << clip.decoded << " decoded, "
                  << clip.seeks << " seeks, " << clip.probes << " sampled • " << clip.primary.size()
                  << " PixAI, " << clip.secondary.size() << " WD • decode " << elapsed(begin) << "s\n";
        Tags tags;
        const auto total=clip.primary.size()+clip.secondary.size();
        size_t index=0;
        auto tag=[&](const Model& model, std::vector<Frame>& frames) {
            if (frames.empty()) return;
            std::vector<float> scores;
            for (auto& frame:frames) {
                auto values=infer(model,frame.image,index++,total,frame.seconds);
                frame.image={};
                if (scores.empty()) scores=std::move(values);
                else for (size_t i=0; i<scores.size(); ++i) scores[i]=std::max(scores[i],values[i]);
            }
            merge(model,scores,args,tags);
        };
        tag(pixai,clip.primary);
        if (!clip.secondary.empty()) {
            if (!call && !cli_contract::worker::active()) sessions.primary.reset();
            tag(wd,clip.secondary);
            if (!call && !cli_contract::worker::active()) sessions.secondary.reset();
        }
        return tags;
    }
};

std::string errorLine(std::string_view id, std::string_view message, const fs::path* file=nullptr) {
    std::ostringstream out;
    out << R"({"result":null,"error":{"id":)";
    writeString(out,id);
    out << R"(,"message":)";
    writeString(out,message);
    if (file) {
        out << R"(,"file":)";
        writeString(out,file->native());
    }
    out << "}}\n";
    return out.str();
}

void page(std::vector<Input>& inputs, mcp::Call& call) {
    constexpr size_t limit=25;
    if (!call.cursor.empty()) {
        auto start=std::lower_bound(inputs.begin(),inputs.end(),Input{call.cursor,{}},naturalLess);
        if (start==inputs.end() || start->path.native()!=call.cursor)
            throw std::invalid_argument("Invalid folder cursor. Restart with the first page.");
        inputs.erase(inputs.begin(),start);
    }
    using Json=nlohmann::ordered_json;
    Json next=nullptr;
    if (inputs.size()>limit) {
        next=inputs[limit].path.native();
        inputs.resize(limit);
    }
    call.response={{"result",{{"files",Json::array()},{"next_cursor",next}}},{"error",nullptr}};
}

int run(const cli_contract::Input& request, Sessions& sessions, mcp::Call* call=nullptr) {
    auto start=Clock::now();
    auto args=options(request);
    std::error_code ec;
    const bool directory=fs::is_directory(args.input,ec);
    Tagger tagger(args,sessions,directory,call);
    std::vector<Input> inputs;
    if (directory) {
        collect(args.input,args.recursive,inputs,tagger.stop);
        if (tagger.stop.stop_requested()) return 130;
        if (inputs.empty()) inputs.push_back({args.input,"No supported media files found."});
        std::sort(inputs.begin(),inputs.end(),naturalLess);
        if (call) page(inputs,*call);
    } else {
        if (call && !call->cursor.empty()) throw std::invalid_argument("A cursor requires a folder input.");
        inputs.push_back({args.input,{}});
    }
    std::cerr << std::fixed << std::setprecision(3);
    size_t failed=0;
    auto deliver=[&](const std::string& line) {
        if (!call) return respond(line);
        auto body=nlohmann::ordered_json::parse(line);
        if (directory) call->response["result"]["files"].push_back(std::move(body));
        else call->response=std::move(body);
    };
    auto emit=[&](const Input& input, const Tags& tags) {
        if (!input.error.empty()) {
            ++failed;
            std::cerr << "frametag: " << input.path.string() << ": " << input.error << '\n';
            deliver(errorLine("tagging-failed",input.error,&input.path));
            return;
        } else {
            std::cerr << input.path.string() << " • " << tags.size() << " tags\n";
        }
        std::ostringstream out;
        out << R"({"result":{)";
        if (directory) {
            out << R"("file":)";
            writeString(out,input.path.native());
            out << ',';
        }
        printTags(out,tags,args);
        out << "},\"error\":null}\n";
        deliver(out.str());
    };
    for (size_t i=0; i<inputs.size(); ++i) {
        if (tagger.stop.stop_requested()) return 130;
        auto& input=inputs[i];
        Tags tags;
        if (input.error.empty()) {
            try {
                if (auto image=openImage(input.path))
                    merge(pixai,tagger.infer(pixai,*image,i,inputs.size()),args,tags);
                else
                    tags=tagger.video(input.path);
            } catch (const std::exception& e) {
                input.error=e.what();
            }
        }
        if (tagger.stop.stop_requested()) return 130;
        emit(input,tags);
        if (directory) tagger.progress(int((i+1)*99/inputs.size()));
    }
    double seconds=elapsed(start);
    const auto succeeded=inputs.size()-failed;
    std::cerr << succeeded << "/" << inputs.size() << " files • " << seconds << "s • "
              << succeeded/seconds << " files/s • peak RSS "
              << std::setprecision(1) << peakBytes()/1048576.0 << " MiB\n";
    return failed ? 1 : 0;
}
}

int main(int argc,char** argv) {
    @autoreleasepool {
        try {
            Sessions sessions;
            return cli_contract::run(argc,argv,[&](const cli_contract::Input& request) {
                if (request.mcp()) {
                    return mcp::serve(request.idle_timeout_seconds(),respond,
                        [&](const cli_contract::Input& task,mcp::Call& call) {
                            @autoreleasepool { return run(task,sessions,&call); }
                        },
                        [&] { sessions.unload(); });
                }
                try { return run(request,sessions); }
                catch (const std::invalid_argument& ex) {
                    respond(errorLine("invalid-options",ex.what()));
                    return 2;
                }
                catch (const std::exception& ex) {
                    respond(errorLine("runtime-error",ex.what()));
                    return 1;
                }
            });
        } catch (const std::exception& ex) {
            std::cerr << "frametag: " << ex.what() << '\n';
            return 1;
        }
    }
}
