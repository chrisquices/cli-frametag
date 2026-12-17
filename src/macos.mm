#include "media.hpp"
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Accelerate/Accelerate.h>
#include <mach/mach.h>
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <mach-o/ldsyms.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <thread>
#include <memory>
#include <stdexcept>

namespace frametag {
// The OS loads just the code. Each signed note has a page-aligned extent
// so the model can be mapped on demand and released before the next one.
static const note_command* noteFor(std::string_view name) {
    auto cmd = reinterpret_cast<const uint8_t*>(&_mh_execute_header + 1);
    for (uint32_t i = 0; i < _mh_execute_header.ncmds; ++i) {
        auto lc = reinterpret_cast<const load_command*>(cmd);
        if (lc->cmd == LC_NOTE && lc->cmdsize == sizeof(note_command)) {
            auto note = reinterpret_cast<const note_command*>(cmd);
            auto length = strnlen(note->data_owner, sizeof(note->data_owner));
            if (name == std::string_view(note->data_owner, length)) return note;
        }
        cmd += lc->cmdsize;
    }
    return nullptr;
}

Resource::Resource(std::string_view name) {
    auto note = noteFor(name);
    if (!note || !note->size)
        throw std::runtime_error("Missing embedded "+std::string(name)+". Rebuild the executable.");
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::vector<char> path(size);
    if (_NSGetExecutablePath(path.data(), &size) != 0)
        throw std::runtime_error("Cannot locate the running executable.");
    int fd = open(path.data(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::system_error(errno, std::generic_category(), "Cannot read embedded weights");
    struct stat info{};
    if (fstat(fd, &info) != 0) {
        int error = errno;
        close(fd);
        throw std::system_error(error, std::generic_category(), "Cannot inspect executable size");
    }
    auto length = static_cast<uint64_t>(info.st_size);
    if (note->offset > length || note->size > length - note->offset) {
        close(fd);
        throw std::runtime_error("Truncated model data. Restore the complete signed binary.");
    }
    void* data = mmap(nullptr, note->size, PROT_READ, MAP_PRIVATE, fd, note->offset);
    int error = errno;
    close(fd);
    if (data == MAP_FAILED)
        throw std::system_error(error, std::generic_category(), "Cannot map "+std::string(name));
    bytes = {static_cast<const uint8_t*>(data), static_cast<size_t>(note->size)};
}

Resource::~Resource() { munmap(const_cast<uint8_t*>(bytes.data()), bytes.size()); }

unsigned computeThreads() {
    unsigned cores = 0;
    size_t n = sizeof(cores);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &cores, &n, nullptr, 0) != 0 || cores == 0)
        cores = std::max(1u, std::thread::hardware_concurrency() / 2);
    return cores;
}

std::optional<uint64_t> availableBytes() {
    vm_statistics64_data_t stats{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    auto host = mach_host_self();
    auto result = host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&stats), &count);
    mach_port_deallocate(mach_task_self(), host);
    if (result != KERN_SUCCESS) return std::nullopt;
    // Estimate reclaimable RAM. macOS already includes speculative pages in free_count.
    return (uint64_t{stats.free_count} + stats.inactive_count) * vm_page_size;
}

uint64_t peakBytes() {
    struct rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    return usage.ru_maxrss;
}

template<class T> static auto own(T value) {
    return std::unique_ptr<std::remove_pointer_t<T>, decltype(&CFRelease)>(value, CFRelease);
}

std::optional<Image> readImage(const std::filesystem::path& file) {
    @autoreleasepool {
        auto url = own(CFURLCreateFromFileSystemRepresentation(nullptr,
            reinterpret_cast<const UInt8*>(file.c_str()), file.native().size(), false));
        if (!url) throw std::runtime_error("Cannot represent the file path as a local URL.");
        auto source = own(CGImageSourceCreateWithURL(url.get(), nullptr));
        if (!source) return std::nullopt;
        const auto count = CGImageSourceGetCount(source.get());
        if (!count) return std::nullopt;
        auto props = own(CGImageSourceCopyPropertiesAtIndex(source.get(), 0, nullptr));
        NSDictionary* properties = (__bridge NSDictionary*)props.get();
        if (count > 1) {
            // Only timed images go to FFmpeg. For documents such as TIFF, tag page zero.
            NSString* type = (__bridge NSString*)CGImageSourceGetType(source.get());
            NSArray* animated = @[@"com.compuserve.gif", @"public.png", @"org.webmproject.webp",
                                  @"public.heics", @"public.avif", @"public.avis", @"public.jpeg-xl"];
            if (!type || [animated containsObject:type] || properties[(__bridge NSString*)kCGImagePropertyHEICSDictionary])
                return std::nullopt;
        }
        unsigned long w = [properties[(__bridge NSString*)kCGImagePropertyPixelWidth] unsignedLongValue];
        unsigned long h = [properties[(__bridge NSString*)kCGImagePropertyPixelHeight] unsignedLongValue];
        if (!w || !h || w > 100000000 / h)
            throw std::runtime_error("Missing image dimensions or over 100 megapixels. Resize or re-export the file.");
        NSDictionary* options = @{
            (__bridge NSString*)kCGImageSourceCreateThumbnailFromImageAlways: @YES,
            (__bridge NSString*)kCGImageSourceCreateThumbnailWithTransform: @YES,
            (__bridge NSString*)kCGImageSourceThumbnailMaxPixelSize: @(std::min(4096UL,std::max(w,h))),
            (__bridge NSString*)kCGImageSourceShouldCacheImmediately: @YES
        };
        auto image = own(CGImageSourceCreateThumbnailAtIndex(source.get(), 0, (__bridge CFDictionaryRef)options));
        if (!image || CGImageSourceGetStatusAtIndex(source.get(), 0) < kCGImageStatusComplete)
            throw std::runtime_error("Image decoding failed or data is incomplete. Re-download or re-export the file.");
        w = CGImageGetWidth(image.get());
        h = CGImageGetHeight(image.get());
        if (!w || !h || w > 4096 || h > 4096) throw std::runtime_error("ImageIO returned invalid thumbnail dimensions.");
        Image decoded {w, h, std::vector<uint8_t>(w*h*4, 255)};
        auto space = own(CGColorSpaceCreateWithName(kCGColorSpaceSRGB));
        auto context = own(CGBitmapContextCreate(decoded.pixels.data(), w, h, 8, w*4, space.get(),
            static_cast<uint32_t>(kCGImageAlphaPremultipliedLast) | kCGBitmapByteOrder32Big));
        if (!context) throw std::runtime_error("Could not allocate an sRGB bitmap. Free some memory and retry.");
        CGContextDrawImage(context.get(), CGRectMake(0, 0, w, h), image.get());
        return decoded;
    }
}

Image resize(const Image& original, size_t w, size_t h) {
    Image scaled {w,h,std::vector<uint8_t>(4*w*h)};
    vImage_Buffer src {const_cast<uint8_t*>(original.pixels.data()), original.height, original.width, original.width*4};
    vImage_Buffer dest {scaled.pixels.data(), h, w, w*4};
    auto status = vImageScale_ARGB8888(&src, &dest, nullptr, kvImageHighQualityResampling);
    if (status != kvImageNoError) throw std::runtime_error("Image resampling failed (vImage error "+std::to_string(status)+").");
    return scaled;
}
}
