#include "sampling.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace frametag {
namespace {
constexpr size_t maxPrimary=12;
constexpr size_t secondaryRatio=3;
constexpr double fullBudgetSeconds=180;
constexpr size_t maxSamples=maxPrimary*(1+secondaryRatio);
constexpr int maxChannelDelta=16;
}

bool Sampler::duplicate(const Shot& a, const Shot& b) {
    const auto& x=a.frame.image;
    const auto& y=b.frame.image;
    if (x.width!=y.width || x.height!=y.height) return false;
    // The preview can rule out a match, never confirm one.
    for (size_t i=0; i<a.preview.size(); ++i)
        if (std::abs(a.preview[i]-b.preview[i])>maxChannelDelta) return false;
    if (x.pixels==y.pixels) return true;

    // Require 99% similarity (1 - normalized RMS error) in every tile.
    // A small, high-contrast change also vetoes a match on its own.
    constexpr double tolerance=255*0.01;
    for (size_t top=0; top<x.height; top+=16) {
        size_t bottom=std::min(top+16,x.height);
        for (size_t left=0; left<x.width; left+=16) {
            size_t right=std::min(left+16,x.width);
            unsigned error=0;
            for (size_t row=top; row<bottom; ++row) {
                size_t i=4*(row*x.width+left);
                for (size_t col=left; col<right; ++col,i+=4) {
                    for (size_t c=0; c<3; ++c) {
                        int delta=x.pixels[i+c]-y.pixels[i+c];
                        if (std::abs(delta)>maxChannelDelta) return false;
                        error+=delta*delta;
                    }
                }
            }
            if (error>tolerance*tolerance*3*(bottom-top)*(right-left)) return false;
        }
    }
    return true;
}

void Sampler::consider(Frame frame) {
    ++probes;
    Shot shot{std::move(frame),0,{}};
    shot.last=shot.frame.seconds;
    const auto& image=shot.frame.image;
    size_t offset=0;
    for (size_t y=0; y<16; ++y) {
        size_t row=(2*y+1)*image.height/32;
        for (size_t x=0; x<16; ++x) {
            size_t col=(2*x+1)*image.width/32;
            size_t i=4*(row*image.width+col);
            for (size_t c=0;c<3;++c) shot.preview[offset++]=image.pixels[i+c];
        }
    }
    // Always compare with the retained image. Comparing with the last discarded
    // frame instead would make gradual motion disappear.
    for (auto it=shots.rbegin(); it!=shots.rend(); ++it) {
        if (!duplicate(shot,*it)) continue;
        contiguous=contiguous && it==shots.rbegin();
        if (contiguous) it->last=shot.last;
        return;
    }
    contiguous=true;
    shots.push_back(std::move(shot));
    // Keep alternates for the final selection, bounded independently of duration.
    if (shots.size()>2*maxSamples) removeLeastDistinct(shots.back().last,true);
}

Frame Sampler::removeLeastDistinct(double duration, bool scanning) {
    // Treat a change in scene as extra distance in time. A frame flanked by
    // similar, closely spaced frames contributes least to coverage.
    auto gap=[&](const Shot& a,const Shot& b) {
        unsigned difference=0;
        for (size_t i=0; i<a.preview.size(); ++i)
            difference+=std::abs(a.preview[i]-b.preview[i]);
        double change=difference/(255.0*a.preview.size());
        return b.center()-a.center()+change*duration/maxSamples;
    };
    double best=std::numeric_limits<double>::infinity();
    size_t drop=0;
    double before=2*shots.front().center();
    for (size_t i=0; i<shots.size(); ++i) {
        bool last=i+1==shots.size();
        if (last && scanning) break;  // preserve the anchor of the current shot
        double after=last ? 2*(duration-shots[i].center()) : gap(shots[i],shots[i+1]);
        if (before*after<best) {
            best=before*after;
            drop=i;
        }
        before=after;
    }
    Frame result=std::move(shots[drop].frame);
    shots.erase(shots.begin()+drop);
    return result;
}

Video Sampler::finish(double duration) {
    if (shots.empty()) throw std::runtime_error("No video frames could be decoded. Check the file for missing or damaged video data.");
    Video result;
    result.duration=duration;
    result.probes=probes;
    double fraction=(std::clamp(duration,1.0,fullBudgetSeconds)-1)/(fullBudgetSeconds-1);
    size_t primary=1+static_cast<size_t>(std::ceil(fraction*(maxPrimary-1)));
    size_t secondary=primary==1 ? 0 : secondaryRatio*primary;
    while (shots.size()>primary+secondary) removeLeastDistinct(duration,false);
    // Allocate the most representative frames to PixAI. WD only gets distinct
    // leftovers, so six slides in a minute use five PixAI calls and one WD call.
    while (shots.size()>primary)
        result.secondary.push_back(removeLeastDistinct(duration,false));
    for (auto& shot:shots) result.primary.push_back(std::move(shot.frame));
    std::sort(result.secondary.begin(),result.secondary.end(),
              [](const Frame& a,const Frame& b){return a.seconds<b.seconds;});
    return result;
}
}
