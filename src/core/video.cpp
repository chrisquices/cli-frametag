#include "sampling.hpp"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

namespace frametag {
namespace {
template<auto release, class T> auto own(T* ptr) {
    if (!ptr) throw std::bad_alloc();
    auto dispose=[](T* p){ release(&p); };
    return std::unique_ptr<T,decltype(dispose)>(ptr,dispose);
}

void check(int code, const std::string& operation) {
    if (code>=0) return;
    char error[AV_ERROR_MAX_STRING_SIZE]{};
    av_strerror(code,error,sizeof(error));
    throw std::runtime_error(operation+": "+error);
}

// Orientation lives on the stream in many phone recordings, or on each frame
// when supplied by the decoder. Preserve reflections as well as quarter turns.
struct Orientation {
    bool transpose=false, flipX=false, flipY=false;
};

Orientation orientation(const AVFrame* frame, const AVCodecParameters* params) {
    const auto* side=av_frame_get_side_data(frame,AV_FRAME_DATA_DISPLAYMATRIX);
    const auto* track=av_packet_side_data_get(params->coded_side_data,
        params->nb_coded_side_data,AV_PKT_DATA_DISPLAYMATRIX);
    if (!side && !track) return {};
    int32_t m[9];
    if ((side ? side->size : track->size)<sizeof(m))
        throw std::runtime_error("Truncated display matrix. Re-export the video with its rotation applied.");
    std::memcpy(m,side ? side->data : track->data,sizeof(m));
    if (std::abs(double(m[1]))>std::abs(double(m[0]))) return {true,m[3]<0,m[1]<0};
    return {false,m[0]<0,m[4]<0};
}

Image convert(SwsContext* scaler, AVFormatContext* input, AVStream* stream,
              AVFrame* frame, size_t maxEdge) {
    auto sar=av_guess_sample_aspect_ratio(input,stream,frame);
    double aspect=sar.num>0 && sar.den>0 ? av_q2d(sar) : 1;
    double width=frame->width*aspect, height=frame->height;
    double scale=std::min(1.,maxEdge/std::max(width,height));
    auto rgba=own<av_frame_free>(av_frame_alloc());
    rgba->width=std::max(1L,std::lround(width*scale));
    rgba->height=std::max(1L,std::lround(height*scale));
    rgba->format=AV_PIX_FMT_RGBA;
    rgba->colorspace=AVCOL_SPC_RGB;
    rgba->color_range=AVCOL_RANGE_JPEG;
    check(sws_scale_frame(scaler,rgba.get(),frame),"FFmpeg could not convert the frame to RGB");

    size_t w=rgba->width, h=rgba->height;
    auto transform=orientation(frame,stream->codecpar);
    Image image{transform.transpose?h:w,transform.transpose?w:h,std::vector<uint8_t>(4*w*h)};
    const auto* format=av_pix_fmt_desc_get(static_cast<AVPixelFormat>(frame->format));
    bool alpha=format && (format->flags&AV_PIX_FMT_FLAG_ALPHA);
    for (size_t y=0;y<h;++y) {
        const auto* row=rgba->data[0]+static_cast<ptrdiff_t>(y)*rgba->linesize[0];
        if (!alpha && !transform.transpose && !transform.flipX && !transform.flipY) {
            std::memcpy(image.pixels.data()+y*w*4,row,w*4);
            continue;
        }
        for (size_t x=0;x<w;++x) {
            size_t dx=transform.transpose?y:x, dy=transform.transpose?x:y;
            if (transform.flipX) dx=image.width-1-dx;
            if (transform.flipY) dy=image.height-1-dy;
            auto* dst=image.pixels.data()+4*(dy*image.width+dx);
            const auto* src=row+4*x;
            for (size_t c=0;c<3;++c) dst[c]=255-((255-src[c])*src[3]+127)/255;
            dst[3]=255;
        }
    }
    return image;
}

struct SeekFailed {};

Video scan(const std::filesystem::path& file, size_t maxEdge, bool allowSeeks, std::stop_token stop) {
    av_log_set_level(AV_LOG_ERROR);
    // Open only the requested file. A playlist cannot open other media or URLs.
    auto path=std::filesystem::absolute(file).string();
    AVIOContext* rawIO=nullptr;
    AVIOInterruptCB interrupt{[](void* token) {
        return static_cast<int>(static_cast<std::stop_token*>(token)->stop_requested());
    },&stop};
    check(avio_open2(&rawIO,path.c_str(),AVIO_FLAG_READ,&interrupt,nullptr),"Cannot open the file for video decoding");
    auto io=own<avio_closep>(rawIO);
    auto* rawInput=avformat_alloc_context();
    if (!rawInput) throw std::bad_alloc();
    rawInput->pb=io.get();
    rawInput->interrupt_callback=interrupt;
    rawInput->flags|=AVFMT_FLAG_CUSTOM_IO;
    rawInput->io_open=[](AVFormatContext*,AVIOContext**,const char*,int,AVDictionary**){
        return AVERROR(EPERM);
    };
    check(avformat_open_input(&rawInput,path.c_str(),nullptr,nullptr),
          "Cannot recognize an image or video. Check the file format and download");
    auto input=own<avformat_close_input>(rawInput);
    check(avformat_find_stream_info(input.get(),nullptr),"Cannot read the media stream metadata");
    int index=av_find_best_stream(input.get(),AVMEDIA_TYPE_VIDEO,-1,-1,nullptr,0);
    if (index<0 || input->streams[index]->disposition&AV_DISPOSITION_ATTACHED_PIC)
        throw std::runtime_error("No video track found. Supply an image, animated image or video with a visual track.");
    auto* stream=input->streams[index];
    auto* params=stream->codecpar;
    for (unsigned i=0;i<input->nb_streams;++i)
        if (input->streams[i]!=stream) input->streams[i]->discard=AVDISCARD_ALL;
    const auto* codec=avcodec_find_decoder(params->codec_id);
    if (!codec) throw std::runtime_error(std::string("No decoder for ")+avcodec_get_name(params->codec_id)+
                                         ". Re-export the video as H.264 or HEVC.");
    auto decoder=own<avcodec_free_context>(avcodec_alloc_context3(codec));
    check(avcodec_parameters_to_context(decoder.get(),params),"Cannot read video codec parameters");
    decoder->pkt_timebase=stream->time_base;
    decoder->max_pixels=100000000;
    decoder->thread_count=std::min(4u,computeThreads());
    decoder->err_recognition=AV_EF_EXPLODE;
    check(avcodec_open2(decoder.get(),codec,nullptr),std::string("Cannot start the ")+codec->name+" decoder");

    if (stream->time_base.num<=0 || stream->time_base.den<=0)
        throw std::runtime_error("The video has no valid time base. Re-export it with presentation timestamps.");
    const double tick=av_q2d(stream->time_base);
    const double declared=stream->duration>0 ? stream->duration*tick : 0;
    const double estimate=declared>0 ? declared : std::max<int64_t>(0,input->duration)/double(AV_TIME_BASE);
    const auto rate=av_guess_frame_rate(input.get(),stream,nullptr);
    const double fallback=rate.num>0 && rate.den>0 ? 1/av_q2d(rate) : 1./30;
    const auto* brand=av_dict_get(input->metadata,"major_brand",nullptr,0);
    const bool animation=params->codec_id==AV_CODEC_ID_GIF || params->codec_id==AV_CODEC_ID_APNG ||
                         params->codec_id==AV_CODEC_ID_WEBP_ANIM ||
                         (params->codec_id==AV_CODEC_ID_AV1 && brand && std::strcmp(brand->value,"avis")==0);
    const bool sparse=allowSeeks && !animation && estimate>Sampler::fullBudgetSeconds &&
        (io->seekable&AVIO_SEEKABLE_NORMAL) &&
        (declared>0 || input->duration_estimation_method!=AVFMT_DURATION_FROM_BITRATE);
    // Oversample the inference budget for scene selection. Short clips still
    // get dense coverage, including every composited frame of an animation.
    double step=1./12;
    if (sparse) step=estimate/(3*Sampler::maxSamples);
    else if (animation) step=0;
    else if (estimate>0) step=std::max(estimate/1440.,std::min(estimate/96.,0.125));
    auto scaler=own<sws_free_context>(sws_alloc_context());
    auto frame=own<av_frame_free>(av_frame_alloc());
    auto packet=own<av_packet_free>(av_packet_alloc());
    Sampler sampler;
    double next=0, end=0, previous=-1;
    std::optional<double> origin;
    size_t decoded=0, seeks=0, damaged=0;
    bool afterSeek=false, needKey=false;

    auto seekAhead=[&]() {
        // Avoid flushing the decoder to revisit the same group of pictures.
        const double lead=std::max(0.25,8*fallback);
        if (next-end<=lead) return;
        double stamp=(*origin+next)/tick;
        if (stamp>=double(INT64_MAX) || stamp<=double(INT64_MIN)) throw SeekFailed{};
        auto target=static_cast<int64_t>(std::floor(stamp));
        // Some demuxers (notably Matroska) initially index just the packets
        // read so far. A stale last entry cannot rule out a later keyframe.
        auto count=avformat_index_get_entries_count(stream);
        auto last=count ? avformat_index_get_entry(stream,count-1) : nullptr;
        if (last && last->timestamp>=target && !(input->iformat->flags&AVFMT_TS_DISCONT)) {
            auto key=avformat_index_get_entry_from_timestamp(stream,target,AVSEEK_FLAG_BACKWARD);
            if (!key || key->timestamp*tick-*origin<=end+lead) return;
        } else {
            // Without a complete index, a seek can land on a non-key packet.
            // Leave time to reach the next independently decodable picture.
            constexpr double preroll=2;
            if (next-end<=preroll+lead) return;
            target=static_cast<int64_t>(std::floor((*origin+next-preroll)/tick));
        }
        if (av_seek_frame(input.get(),index,target,AVSEEK_FLAG_BACKWARD)<0) throw SeekFailed{};
        avcodec_flush_buffers(decoder.get());
        afterSeek=needKey=true;
        ++seeks;
    };

    auto skipDamage=[&] {
        // A corrupt result just after seeking can also mean a bad seek. Reopen
        // sequentially before deciding to drop anything from the actual stream.
        if (afterSeek) throw SeekFailed{};
        ++damaged;
    };
    auto decode=[&](const AVPacket* data) {
        int status=avcodec_send_packet(decoder.get(),data);
        if (status==AVERROR_INVALIDDATA) return skipDamage();
        if (afterSeek && status<0) throw SeekFailed{};
        if (status<0) check(status,std::string("Cannot read ")+codec->name+" packet near "+std::to_string(end)+"s");
        for (;;) {
            status=avcodec_receive_frame(decoder.get(),frame.get());
            if (status==AVERROR(EAGAIN) || status==AVERROR_EOF) return;
            if (status==AVERROR_INVALIDDATA) {
                // Delayed frames can still be available, including while draining at EOF.
                skipDamage();
                continue;
            }
            if (afterSeek && status<0) throw SeekFailed{};
            if (status<0) check(status,std::string("Cannot decode ")+codec->name+" frame near "+std::to_string(end)+"s");
            if ((frame->flags&AV_FRAME_FLAG_CORRUPT) || frame->decode_error_flags) {
                skipDamage();
                av_frame_unref(frame.get());
                continue;
            }
            ++decoded;
            double seconds=end;
            if (frame->best_effort_timestamp!=AV_NOPTS_VALUE) {
                double pts=frame->best_effort_timestamp*tick;
                if (!origin) {
                    origin=pts-end;
                    // Preserve timestamps when the first keyframe was damaged.
                    if (damaged && stream->start_time!=AV_NOPTS_VALUE)
                        origin=std::min(*origin,stream->start_time*tick);
                }
                if (sparse || pts-*origin>previous) seconds=pts-*origin;
            } else if (sparse) {
                throw SeekFailed{};
            }
            if (afterSeek && seconds>next+std::max(0.25,2*fallback)) throw SeekFailed{};
            afterSeek=false;
            previous=seconds;
            end=seconds+(frame->duration>0 ? frame->duration*tick : fallback);
            if (seconds+1e-8>=next) {
                sampler.consider({convert(scaler.get(),input.get(),stream,frame.get(),maxEdge),seconds});
                if (step>0) next=(std::floor((seconds+1e-8)/step)+1)*step;
            }
            av_frame_unref(frame.get());
        }
    };
    for (;;) {
        if (stop.stop_requested()) throw std::runtime_error("Cancelled.");
        double before=next;
        int status=av_read_frame(input.get(),packet.get());
        if (status==AVERROR_EOF) break;
        check(status,"Error reading the video stream");
        if (packet->stream_index==index && (!needKey || (packet->flags&AV_PKT_FLAG_KEY))) {
            needKey=false;
            if (packet->flags&AV_PKT_FLAG_CORRUPT) skipDamage();
            else decode(packet.get());
        }
        av_packet_unref(packet.get());
        if (sparse && next!=before) {
            if (next+1e-8>=estimate) break;
            seekAhead();
        }
    }
    check(io->error,"I/O error while reading the video file");
    if (!sparse || next+1e-8<estimate) decode(nullptr); // drain delayed B-frames at EOF
    if (sparse && afterSeek) throw SeekFailed{};
    // A longer audio track can inflate the container duration. At a clean
    // video EOF, use the last decoded frame instead of rescanning the file.
    if (sparse && next+1e-8>=estimate) end=estimate;
    else if (declared>0 && std::abs(end-declared)<=std::max(tick,fallback)) end=declared;
    auto video=sampler.finish(end);
    video.decoded=decoded;
    video.seeks=seeks;
    video.damaged=damaged;
    video.retried=!allowSeeks;
    return video;
}
}

Video readVideo(const std::filesystem::path& file, size_t maxEdge, std::stop_token stop) {
    try {
        return scan(file,maxEdge,true,stop);
    } catch (const SeekFailed&) {
        // A failed seek can leave both the demuxer and decoder at an unknown
        // position. Reopen the source and discard the incomplete selection.
        return scan(file,maxEdge,false,stop);
    }
}
}
