// Exercise the production demuxer, decoder and sampler without running inference.
#include "media.hpp"
#include <iostream>

unsigned frametag::computeThreads() { return 2; }

int main(int argc, char** argv) {
    if (argc!=2) return 2;
    try {
        auto clip=frametag::readVideo(argv[1],96);
        std::cout << clip.duration << ' ' << clip.decoded << ' ' << clip.seeks << ' ' << clip.probes
                  << ' ' << clip.damaged << ' ' << clip.retried << '\n';
        for (const auto* frames : {&clip.primary,&clip.secondary}) {
            for (const auto& frame : *frames) std::cout << frame.seconds << ' ';
            std::cout << '\n';
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
