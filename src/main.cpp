#include "inference.hpp"
#include <algorithm>
#include <array>
#include <bitset>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unistd.h>

namespace {
using namespace frametag;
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
    std::filesystem::path path;
    int threshold=50;
    Categories categories;
    bool grouped=false;
    bool gpu=false;
};

size_t categoryIndex(std::string_view name) {
    return std::find(categoryNames.begin(),categoryNames.end(),name)-categoryNames.begin();
}

Categories parseCategories(std::string_view list) {
    Categories selected;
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

int integer(std::string_view text, const char* error) {
    int value;
    auto end=text.data()+text.size();
    auto [ptr,ec]=std::from_chars(text.data(),end,value);
    if (ec!=std::errc{} || ptr!=end) throw std::invalid_argument(error);
    return value;
}

Options parse(int argc, char** argv) {
    Options args;
    bool positional=false, setThreshold=false;
    for (int i=1; i<argc; ++i) {
        std::string_view arg=argv[i];
        if (!positional && arg=="--") { positional=true; continue; }
        if (!positional && arg=="--threshold") {
            if (setThreshold || ++i==argc) throw std::invalid_argument("Supply --threshold once, followed by 0 to 100.");
            setThreshold=true;
            args.threshold=integer(argv[i],"--threshold needs a whole percentage from 0 to 100.");
            if (args.threshold<0 || args.threshold>100) throw std::invalid_argument("--threshold must be between 0 and 100.");
        } else if (!positional && arg=="--categories") {
            if (args.categories.any() || ++i==argc || std::string_view(argv[i]).starts_with("-"))
                throw std::invalid_argument("Supply --categories once, followed by a list such as general,character.");
            args.categories=parseCategories(argv[i]);
        } else if (!positional && arg=="--grouped") {
            args.grouped=true;
        } else if (!positional && arg.starts_with("-")) {
            throw std::invalid_argument("Unknown option "+std::string(arg)+". Use --help to list options.");
        } else {
            if (!args.path.empty() || arg.empty()) throw std::invalid_argument("Provide exactly one image or video path.");
            args.path=arg;
        }
    }
    if (args.path.empty()) throw std::invalid_argument("Missing image or video path. Run with --help for usage.");
    if (args.categories.none()) args.categories.set();
    if (const char* device=std::getenv("FRAMETAG_DEVICE")) {
        if (std::string_view(device)=="gpu") args.gpu=true;
        else if (std::string_view(device)!="cpu") throw std::invalid_argument("FRAMETAG_DEVICE must be cpu or gpu.");
    } else {
        args.gpu=hasGPU();
    }
    return args;
}

size_t merge(const Model& model, const std::vector<float>& scores, float threshold,
             Categories categories, Tags& tags) {
    Resource table(model.vocabulary);
    std::string_view rows(reinterpret_cast<const char*>(table.bytes.data()),table.bytes.size());
    size_t kept=0;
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
        if (!categories[category]) continue;
        auto name=row.substr(tab+1);
        auto [it,added]=tags.try_emplace(std::string(name),Match{value,category});
        if (!added) it->second.score=std::max(it->second.score,value);
        ++kept;
    }
    if (!rows.empty()) throw std::runtime_error("Too many tags for this model. Check vocabulary version.");
    return kept;
}

void printTags(const Tags& tags, const Options& args) {
    std::vector<std::pair<std::string_view,Match>> sorted(tags.begin(),tags.end());
    std::sort(sorted.begin(),sorted.end(),[](auto a,auto b){
        return a.second.score==b.second.score ? a.first<b.first : a.second.score>b.second.score;
    });
    auto writeScores=[&](std::optional<size_t> category) {
        std::cout << '{';
        bool first=true;
        for (auto [key,match]:sorted) {
            if (category && match.category!=*category) continue;
            if (!first) std::cout << ',';
            first=false;
            std::cout << key << ':' << match.score;
        }
        std::cout << '}';
    };
    std::cout << "{\"tags\":" << std::setprecision(9);
    if (args.grouped) {
        std::cout << '{';
        bool first=true;
        for (size_t i=0; i<categoryNames.size(); ++i) {
            if (!args.categories[i]) continue;
            if (!first) std::cout << ',';
            first=false;
            std::cout << '"' << categoryNames[i] << "\":";
            writeScores(i);
        }
        std::cout << '}';
    } else {
        writeScores(std::nullopt);
    }
    std::cout << "}\n" << std::flush;
    if (!std::cout) throw std::runtime_error("Failed to write JSON to stdout. Check the output destination.");
}

int run(int argc,char** argv) {
    auto start=Clock::now();
    const auto program=std::filesystem::path(argv[0]).filename().string();
    if (argc==2 && std::string_view(argv[1])=="--version") {
        std::cout << program << " 1.0.0\n";
        return 0;
    }
    if (argc==2 && std::string_view(argv[1])=="--help") {
        std::cout << "Usage: " << program << " FILE [--threshold N] [--categories LIST] [--grouped]\n"
                  << "  --threshold   PixAI confidence in percent (integer, 0–100, default 50).\n"
                  << "  --categories  Comma-separated categories, e.g. general,character. Default: all.\n"
                  << "                Available:";
        for (auto name:categoryNames) std::cout << ' ' << name;
        std::cout << "\n  --grouped     Group tags by category in the order above. Default: flat.\n"
                  << "  --version     Print version.\n"
                  << "Images use PixAI. Videos and animations also use WD at 80% on distinct frames.\n"
                  << "Uses Metal when available. Set FRAMETAG_DEVICE=cpu for CPU only.\n"
                  << "JSON goes to stdout. Progress and errors go to stderr.\n";
        return 0;
    }
    auto args=parse(argc,argv);
    std::error_code ec;
    if (!std::filesystem::is_regular_file(args.path,ec))
        throw std::runtime_error("Cannot open "+args.path.string()+": "+(ec?ec.message():"expected a regular file"));
    if (access(args.path.c_str(), R_OK)!=0)
        throw std::runtime_error("Cannot read "+args.path.string()+". Check file permissions.");
    auto image=readImage(args.path);
    Video frames;
    std::cerr << std::fixed << std::setprecision(3);
    if (image) {
        frames.primary.push_back({std::move(*image),0});
    } else {
        std::cerr << "0% Scanning video for distinct frames …\n";
        try {
            frames=readVideo(args.path,pixai.size);
        } catch (const std::exception& e) {
            throw std::runtime_error(args.path.string()+": "+e.what());
        }
        std::cerr << "Video " << frames.duration << "s • " << frames.probes << " frames sampled • "
                  << frames.primary.size() << " PixAI, " << frames.secondary.size() << " WD • scan "
                  << std::chrono::duration<double>(Clock::now()-start).count() << "s\n";
    }
    Tags tags;
    const auto total=frames.primary.size()+frames.secondary.size();
    const bool tty=isatty(STDERR_FILENO);
    size_t done=0;
    auto tag=[&](const Model& model, std::vector<Frame>& batch, int threshold) {
        if (batch.empty()) return;
        auto begin=Clock::now();
        size_t index=0;
        try {
            auto prediction=predict(model,batch,args.gpu,[&](size_t i){
                index=i;
                if (tty) std::cerr << "\033[2K";
                std::cerr << (done+i)*100/total << "% [" << done+i+1 << "/" << total << "] "
                          << model.name << " at " << threshold << "%";
                if (!image) std::cerr << " • " << batch[i].seconds << "s";
                std::cerr << (args.gpu?" • Metal + CPU":" • CPU") << " …" << (tty?"\r":"\n");
            });
            const auto count=merge(model,prediction.scores,threshold/100.f,args.categories,tags);
            auto seconds=std::chrono::duration<double>(Clock::now()-begin).count();
            done+=batch.size();
            if (tty) std::cerr << "\033[2K";
            std::cerr << done*100/total << "% [" << done << "/" << total << "] " << model.name << " • "
                      << count << " tags • " << seconds << "s (setup " << prediction.setupSeconds
                      << "s, inference " << prediction.inferenceSeconds << "s)";
            if (args.gpu) std::cerr << " • Metal " << prediction.dispatches << " projections, " << prediction.gpuSeconds << "s";
            std::cerr << '\n';
        } catch(const std::exception& e) {
            auto location=image ? "" : " at "+std::to_string(batch[index].seconds)+"s";
            throw std::runtime_error(std::string(model.name)+(args.gpu?" (Metal + CPU)":" (CPU)")+
                                     " failed for "+args.path.string()+location+": "+e.what());
        }
        batch.clear();
    };
    tag(pixai,frames.primary,args.threshold);
    tag(wd,frames.secondary,80);
    auto elapsed=std::chrono::duration<double>(Clock::now()-start).count();
    std::cerr << "Merged " << tags.size() << " tags • " << elapsed << "s • peak RSS "
              << std::setprecision(1) << peakBytes()/1048576.0 << " MiB\n";
    printTags(tags,args);
    return 0;
}
}

int main(int argc,char** argv) {
    try { return run(argc,argv); }
    catch (const std::invalid_argument& ex) { std::cerr << "frametag: " << ex.what() << '\n'; return 2; }
    catch (const std::exception& ex) { std::cerr << "frametag: " << ex.what() << '\n'; return 1; }
}
