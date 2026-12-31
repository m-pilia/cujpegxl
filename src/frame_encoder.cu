// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "frame_encoder.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <numeric>
#include <optional>
#include <thread>

#include <cuda_runtime.h>

#include <cuda_fp16.h>

#include "ac_clustering.h"
#include "coeff_order.h"
#include "entropy.h"
#include "frontend_fused.h"
#include "frontend_quantize.h"
#include "frontend_source.h"
#include "input_format.h"
#include "prefix_build.h"
#include "quant_calibration.h"
#include "src/bitstream/container.h"
#include "src/bitstream/frame_assembly.h"
#include "src/bitstream/token_stream.h"
#include "vardct_layout.h"
#include "worker_pool.h"

namespace cujpegxl {
namespace {

using Clock = std::chrono::steady_clock;

constexpr EncodeResult ENCODE_FAILED{EncodeStatus::FAILED, 0};

// The AC groups are packed and copied to the host in this many batches, so that
// the host codes a batch while the device packs and copies the next ones.
constexpr std::size_t AC_BATCHES{4};

constexpr std::size_t TEXTURE_ADDRESS_ALIGNMENT{512};
constexpr std::size_t TEXTURE_PITCH_ALIGNMENT{32};

// About one wake-up latency of a blocked pool thread.
constexpr std::chrono::microseconds PLACEMENT_SPIN{20};

std::size_t batch_begin(std::size_t num_ac, std::size_t b) {
    return b * num_ac / AC_BATCHES;
}

std::size_t aligned_plane_pitch(std::size_t width) {
    return (width + 511) & ~std::size_t{511};
}

// `image` with each plane whose address or pitch a texture cannot sample
// replaced by its copy into `aligned` at aligned_plane_pitch(width), enqueued
// on `stream`. Nullopt on a CUDA error.
std::optional<InputImage> texture_image(InputImage image, std::size_t width,
                                        const std::array<std::uint8_t*, 2>& aligned,
                                        cudaStream_t stream) {
    const FormatInfo& info{format_info(image.format)};
    for (std::size_t p{0}; p < info.plane_count; ++p) {
        if (reinterpret_cast<std::uintptr_t>(image.planes[p]) % TEXTURE_ADDRESS_ALIGNMENT == 0 &&
            image.pitches[p] % TEXTURE_PITCH_ALIGNMENT == 0) {
            continue;
        }
        const std::size_t pitch{aligned_plane_pitch(width)};
        if (cudaMemcpy2DAsync(aligned[p], pitch, image.planes[p], image.pitches[p],
                              row_bytes(info.planes[p], image.width),
                              plane_rows(info.planes[p], image.height), cudaMemcpyDeviceToDevice,
                              stream) != cudaSuccess) {
            return std::nullopt;
        }
        image.planes[p] = aligned[p];
        image.pitches[p] = pitch;
    }
    return image;
}

// Grow-only page-locked host buffer of `T`, kept across frames.
template <typename T>
class PinnedBuffer {
public:
    PinnedBuffer() = default;
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    ~PinnedBuffer() {
        if (data_ != nullptr) {
            cudaFreeHost(data_);
        }
    }

    // Makes room for `count` elements; the contents are not kept.
    bool reserve(std::size_t count) {
        if (count <= capacity_) {
            return true;
        }
        if (data_ != nullptr) {
            cudaFreeHost(data_);
            data_ = nullptr;
            capacity_ = 0;
        }
        // Headroom, so that frames of slowly growing size do not reallocate
        // every time.
        const std::size_t grown{count + count / 4};
        void* p{nullptr};
        if (cudaHostAlloc(&p, grown * sizeof(T), cudaHostAllocPortable) != cudaSuccess) {
            return false;
        }
        data_ = static_cast<T*>(p);
        capacity_ = grown;
        return true;
    }

    T* data() const { return data_; }

private:
    T* data_{nullptr};
    std::size_t capacity_{0};
};

// Grow-only device allocation, kept across frames. Persistent scratch keeps the
// frames in flight independent: per-frame stream-ordered allocations would let
// the pool hand a block freed by one frame's stream to another's, ordering the
// two.
class DeviceArena {
public:
    DeviceArena() = default;
    DeviceArena(const DeviceArena&) = delete;
    DeviceArena& operator=(const DeviceArena&) = delete;
    ~DeviceArena() {
        if (data_ != nullptr) {
            cudaFree(data_);
        }
    }

    // Makes room for `bytes`; the contents are not kept.
    bool reserve(std::size_t bytes) {
        if (bytes <= capacity_) {
            return true;
        }
        if (data_ != nullptr) {
            cudaFree(data_);
            data_ = nullptr;
            capacity_ = 0;
        }
        void* p{nullptr};
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            return false;
        }
        data_ = static_cast<std::uint8_t*>(p);
        capacity_ = bytes;
        return true;
    }

    std::uint8_t* data() const { return data_; }

private:
    std::uint8_t* data_{nullptr};
    std::size_t capacity_{0};
};

// Hands out consecutive ranges from address `base`, each aligned for a texture;
// with base 0 it only measures their total size.
class ArenaCarver {
public:
    explicit ArenaCarver(std::uintptr_t base) : base_{base} {}

    template <typename T>
    T* take(std::size_t count) {
        offset_ = (offset_ + TEXTURE_ADDRESS_ALIGNMENT - 1) & ~(TEXTURE_ADDRESS_ALIGNMENT - 1);
        T* const p{reinterpret_cast<T*>(base_ + offset_)};
        offset_ += count * sizeof(T);
        return p;
    }

    std::size_t size() const { return offset_; }

private:
    std::uintptr_t base_;
    std::size_t offset_{0};
};

// Device tables that every frame of an encoder reads.
struct FrameTables {
    AcTables ac;
    LlfDcTerms llf_dc_terms[LLF_DC_TERM_ENTRIES];
};

struct FrameBuffers {
    // The texture-readable copies of the semi-planar formats' planes.
    std::array<std::uint8_t*, 2> aligned_planes{};
    __half* coeffs{nullptr};
    std::int8_t* acs{nullptr};
    std::int8_t* ytox_map{nullptr};
    std::int8_t* ytob_map{nullptr};
    float* adaptive_field{nullptr};
    std::uint32_t* field_histogram{nullptr};
    std::int32_t* quant_field{nullptr};
    QuantCalibration* calibration{nullptr};
    std::int16_t* ac{nullptr};
    std::int32_t* dc{nullptr};
    std::int32_t* nz_exact{nullptr};
    std::int32_t* nz_grid{nullptr};
    CoeffOrderStats* order_stats{nullptr};
    CoeffOrders* coeff_orders{nullptr};
    std::uint32_t* context_hist{nullptr};
    std::uint8_t* cluster_scratch{nullptr};
    AcClustering* clustering{nullptr};
    std::uint64_t* chunk_sizes{nullptr};
    std::uint32_t* chunk_records{nullptr};
    std::uint32_t* token_records{nullptr};
    std::uint8_t* layout_scratch{nullptr};
    std::uint64_t* chunk_base{nullptr};
    std::uint32_t* layout{nullptr};
    std::uint16_t* entries{nullptr};
    std::uint64_t* raw{nullptr};
    std::uint32_t* ac_counters{nullptr};
    std::uint32_t* dc_group_hist{nullptr};
    std::uint8_t* dc_stats_scratch{nullptr};
    std::size_t* fb_pos{nullptr};
    std::size_t* fbc{nullptr};
    std::uint8_t* dc_depth{nullptr};
    std::uint16_t* dc_bits{nullptr};
    std::uint8_t* am_depth{nullptr};
    std::uint16_t* am_bits{nullptr};
    std::uint8_t* pre{nullptr};
    std::uint32_t* pre_off{nullptr};
    std::uint32_t* pre_bits{nullptr};
    std::uint8_t* mid{nullptr};
    std::uint32_t* mid_off{nullptr};
    std::uint32_t* mid_bits{nullptr};
    std::uint8_t* dc_body{nullptr};
    std::uint32_t* dc_sizes{nullptr};
    std::uint32_t* dc_offsets{nullptr};
    std::uint8_t* dc_scratch{nullptr};
};

FrameBuffers carve_frame_buffers(ArenaCarver& carver, std::size_t width, std::size_t height) {
    const std::size_t blocks{(width / 8) * (height / 8)};
    const std::size_t color_tiles{(((width / 8) + 7) / 8) * (((height / 8) + 7) / 8)};
    const std::size_t num_ac{bitstream::ac_group_count(width, height)};
    const std::size_t num_dc{bitstream::dc_group_count(width, height)};
    const std::size_t codes{num_dc * bitstream::HISTOGRAM_STRIDE};
    return FrameBuffers{
        .aligned_planes = {carver.take<std::uint8_t>(aligned_plane_pitch(width) *
                                                     plane_rows(LUMA_PLANE, height)),
                           carver.take<std::uint8_t>(aligned_plane_pitch(width) *
                                                     plane_rows(CHROMA_420_PLANE, height))},
        .coeffs = carver.take<__half>(3 * blocks * COEFFS_PER_BLOCK),
        .acs = carver.take<std::int8_t>(blocks),
        .ytox_map = carver.take<std::int8_t>(color_tiles),
        .ytob_map = carver.take<std::int8_t>(color_tiles),
        .adaptive_field = carver.take<float>(blocks),
        .field_histogram = carver.take<std::uint32_t>(ADAPTIVE_FIELD_BINS),
        .quant_field = carver.take<std::int32_t>(blocks),
        .calibration = carver.take<QuantCalibration>(1),
        .ac = carver.take<std::int16_t>(3 * blocks * COEFFS_PER_BLOCK),
        .dc = carver.take<std::int32_t>(3 * blocks),
        .nz_exact = carver.take<std::int32_t>(3 * blocks),
        .nz_grid = carver.take<std::int32_t>(3 * blocks),
        .order_stats = carver.take<CoeffOrderStats>(1),
        .coeff_orders = carver.take<CoeffOrders>(1),
        .context_hist = carver.take<std::uint32_t>(AC_NUM_CONTEXTS * AC_CONTEXT_ALPHABET),
        .cluster_scratch = carver.take<std::uint8_t>(ac_cluster_scratch_bytes()),
        .clustering = carver.take<AcClustering>(1),
        .chunk_sizes = carver.take<std::uint64_t>(ac_token_chunks(width, height)),
        .chunk_records = carver.take<std::uint32_t>(ac_token_chunks(width, height)),
        .token_records = carver.take<std::uint32_t>(ac_max_tokens(width, height)),
        .layout_scratch = carver.take<std::uint8_t>(ac_token_layout_scratch_bytes(width, height)),
        .chunk_base = carver.take<std::uint64_t>(ac_token_chunks(width, height)),
        .layout = carver.take<std::uint32_t>(3 * num_ac + 2),
        .entries = carver.take<std::uint16_t>(ac_max_tokens(width, height)),
        .raw = carver.take<std::uint64_t>(ac_max_raw_words(width, height)),
        .ac_counters = carver.take<std::uint32_t>(ac_counter_words(width, height)),
        .dc_group_hist = carver.take<std::uint32_t>(2 * num_dc * AC_HISTOGRAM_SIZE),
        .dc_stats_scratch = carver.take<std::uint8_t>(dc_group_stats_scratch_bytes(width, height)),
        .fb_pos = carver.take<std::size_t>(num_dc * DC_FIRST_BLOCK_STRIDE),
        .fbc = carver.take<std::size_t>(num_dc),
        .dc_depth = carver.take<std::uint8_t>(codes),
        .dc_bits = carver.take<std::uint16_t>(codes),
        .am_depth = carver.take<std::uint8_t>(codes),
        .am_bits = carver.take<std::uint16_t>(codes),
        .pre = carver.take<std::uint8_t>(num_dc * DC_BLOB_STRIDE),
        .pre_off = carver.take<std::uint32_t>(num_dc),
        .pre_bits = carver.take<std::uint32_t>(num_dc),
        .mid = carver.take<std::uint8_t>(num_dc * DC_BLOB_STRIDE),
        .mid_off = carver.take<std::uint32_t>(num_dc),
        .mid_bits = carver.take<std::uint32_t>(num_dc),
        .dc_body = carver.take<std::uint8_t>(section_capacities(width, height).dc_groups),
        .dc_sizes = carver.take<std::uint32_t>(num_dc),
        .dc_offsets = carver.take<std::uint32_t>(num_dc),
        .dc_scratch = carver.take<std::uint8_t>(dc_encode_scratch_bytes(width, height)),
    };
}

// A frame in flight: its parameters and result, and the resources it uses. The
// device work runs on `stream`, with the DC path on `dc_stream`; the AC token
// copies run on the encoder's copy stream.
struct Slot {
    Slot() = default;
    Slot(const Slot&) = delete;
    Slot& operator=(const Slot&) = delete;
    ~Slot() {
        input.reset();
        release();
    }

    // Creates the streams and events on the current device, once.
    bool init();
    void release();
    // Waits until the slot's streams and copies have no queued work. False on a
    // CUDA error.
    bool wait_idle();

    bool ready{false};
    cudaStream_t stream{nullptr};
    cudaStream_t dc_stream{nullptr};
    cudaEvent_t input_ready{nullptr};
    cudaEvent_t forked{nullptr};
    cudaEvent_t layout_copied{nullptr};
    cudaEvent_t dc_sizes_copied{nullptr};
    cudaEvent_t dc_body_copied{nullptr};
    std::array<cudaEvent_t, AC_BATCHES> batch_packed{};
    std::array<cudaEvent_t, AC_BATCHES> batch_copied{};
    std::array<cudaEvent_t, 2> stream_idle{};

    DeviceArena arena;
    FrameBuffers device{};
    PinnedBuffer<QuantCalibration> calibration;
    PinnedBuffer<AcClustering> clustering;
    PinnedBuffer<CoeffOrders> coeff_orders;
    PinnedBuffer<std::uint32_t> layout;
    PinnedBuffer<std::uint32_t> dc_sizes;
    PinnedBuffer<std::uint8_t> dc_body;
    PinnedBuffer<std::uint16_t> entries;
    PinnedBuffer<std::uint64_t> raw;
    std::optional<FrontendInput> input;

    std::size_t width{0};
    std::size_t height{0};
    std::uint8_t* out_file{nullptr};
    std::size_t out_capacity{0};
    bool copies_issued{false};
    EncodeResult result{};
};

bool Slot::init() {
    if (ready) {
        return true;
    }
    release();
    const auto create_event = [](cudaEvent_t& e) {
        return cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
    };
    // Events the host waits on put the waiting thread to sleep instead of spinning.
    const auto create_host_event = [](cudaEvent_t& e) {
        return cudaEventCreateWithFlags(&e, cudaEventDisableTiming | cudaEventBlockingSync) ==
               cudaSuccess;
    };
    // The main stream gets the greatest priority, so that the block scheduler
    // dispatches the AC path's short kernels ahead of pending blocks of the DC
    // path's large grids. Non-blocking, so that the slots' streams do not
    // synchronize with each other through the legacy default stream.
    int least_priority{0};
    int greatest_priority{0};
    ready = cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority) == cudaSuccess &&
            cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, greatest_priority) ==
                cudaSuccess &&
            cudaStreamCreateWithPriority(&dc_stream, cudaStreamNonBlocking, least_priority) ==
                cudaSuccess &&
            create_event(input_ready) && create_event(forked) && create_host_event(layout_copied) &&
            create_host_event(dc_sizes_copied) && create_host_event(dc_body_copied);
    for (std::size_t b{0}; b < AC_BATCHES; ++b) {
        ready = ready && create_event(batch_packed[b]) && create_host_event(batch_copied[b]);
    }
    for (cudaEvent_t& e : stream_idle) {
        ready = ready && create_host_event(e);
    }
    return ready;
}

bool Slot::wait_idle() {
    const std::array<cudaStream_t, 2> streams{stream, dc_stream};
    for (std::size_t i{0}; i < streams.size(); ++i) {
        if (cudaEventRecord(stream_idle[i], streams[i]) != cudaSuccess ||
            cudaEventSynchronize(stream_idle[i]) != cudaSuccess) {
            return false;
        }
    }
    // The copy stream also holds the other slots' copies; the slot's own end
    // with the last batch's.
    return cudaEventSynchronize(batch_copied.back()) == cudaSuccess;
}

void Slot::release() {
    const auto destroy_event = [](cudaEvent_t& e) {
        if (e != nullptr) {
            cudaEventDestroy(e);
            e = nullptr;
        }
    };
    for (cudaEvent_t* e :
         {&input_ready, &forked, &layout_copied, &dc_sizes_copied, &dc_body_copied}) {
        destroy_event(*e);
    }
    for (std::size_t b{0}; b < AC_BATCHES; ++b) {
        destroy_event(batch_packed[b]);
        destroy_event(batch_copied[b]);
    }
    for (cudaEvent_t& e : stream_idle) {
        destroy_event(e);
    }
    for (cudaStream_t* s : {&stream, &dc_stream}) {
        if (*s != nullptr) {
            cudaStreamDestroy(*s);
            *s = nullptr;
        }
    }
    ready = false;
}

enum class Placement : std::uint8_t { PENDING, PLACE, SKIP };

}  // namespace

SectionCapacities section_capacities(std::size_t width, std::size_t height) {
    const std::size_t blocks{(padded_to_blocks(width) / 8) * (padded_to_blocks(height) / 8)};
    const std::size_t num_ac{bitstream::ac_group_count(width, height)};
    const std::size_t num_dc{bitstream::dc_group_count(width, height)};
    return SectionCapacities{3 * blocks * 384 + num_ac * 64 + 4096,
                             48 * blocks + 2 * num_dc * DC_BLOB_STRIDE + num_dc * 64 + 4096,
                             std::size_t{1} << 16};
}

std::size_t max_encoded_size(std::size_t width, std::size_t height) {
    // The container framing, codestream headers, FrameHeader and DcGlobal take
    // well under FIXED_HEADERS_BOUND; a TOC entry takes at most 4 bytes.
    constexpr std::size_t FIXED_HEADERS_BOUND{1024};
    constexpr std::size_t TOC_ENTRY_BOUND{4};
    const std::size_t num_sections{bitstream::dc_group_count(width, height) +
                                   bitstream::ac_group_count(width, height) + 2};
    const SectionCapacities caps{section_capacities(width, height)};
    return caps.ac_groups + caps.dc_groups + caps.ac_global + FIXED_HEADERS_BOUND +
           TOC_ENTRY_BOUND * num_sections;
}

// Frame k uses slot k % depth. submit() enqueues a frame's device work on the
// calling thread; the copy thread enqueues each frame's AC token copies, in order,
// as soon as its token layout lands, so that they do not wait for the host
// stage of the frames before it; the driver thread runs each frame's host stage
// in order, on the worker pool as its thread 0.
struct FrameEncoder::State {
    State(int device_ordinal, GpuArch arch, std::size_t worker_threads, std::size_t pipeline_depth)
        : device{device_ordinal},
          arch{arch},
          depth{pipeline_depth},
          slots{std::make_unique<Slot[]>(pipeline_depth)},
          pool{worker_threads},
          copier{[this] { copy(); }},
          driver{[this] { drive(); }} {}
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    ~State() {
        {
            const std::lock_guard<std::mutex> lock{mutex};
            stop = true;
        }
        submitted_cv.notify_all();
        driver.join();
        copier.join();
        // Also for the slots, released after the body: the calling thread's
        // current device may differ.
        cudaSetDevice(device);
        if (copy_stream != nullptr) {
            cudaStreamDestroy(copy_stream);
        }
    }

    bool init_copy_stream() {
        return copy_stream != nullptr ||
               cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking) == cudaSuccess;
    }

    // Creates the tables on the current device, once.
    bool init_tables(cudaStream_t stream);
    bool enqueue_frame(Slot& slot, const InputImage& image, cudaStream_t input_stream,
                       cudaEvent_t input_consumed, float distance);
    void copy();
    bool issue_copies(Slot& slot);
    bool await_copies(const Slot& slot, std::uint64_t frame);
    void drive();
    EncodeResult code_frame(Slot& slot, std::uint64_t frame);
    bool release_batches(Slot& slot, bitstream::StreamQueue& queue, std::size_t& released);

    const int device;
    const GpuArch arch;
    const std::size_t depth;
    DeviceArena table_memory;
    const FrameTables* tables{nullptr};
    const std::unique_ptr<Slot[]> slots;
    cudaStream_t copy_stream{nullptr};
    WorkerPool pool;

    bitstream::TokenCode code;
    std::vector<bitstream::TokenStream> streams;
    std::vector<std::size_t> order;
    std::vector<bitstream::CodedStream> coded;
    std::vector<std::size_t> slot_end;
    std::vector<std::uint64_t> slot_words;
    std::vector<std::size_t> ac_offsets;
    std::vector<std::uint32_t> section_sizes;

    // Frame counts since construction; submitted changes only in submit(),
    // received only in receive(), copied only on the copy thread, completed only
    // on the driver thread.
    std::mutex mutex;
    std::condition_variable submitted_cv;
    std::condition_variable copied_cv;
    std::condition_variable completed_cv;
    std::uint64_t submitted{0};
    std::uint64_t copied{0};
    std::uint64_t completed{0};
    std::uint64_t received{0};
    bool stop{false};
    std::thread copier;
    std::thread driver;
};

bool FrameEncoder::State::init_tables(cudaStream_t stream) {
    if (tables != nullptr) {
        return true;
    }
    if (!table_memory.reserve(sizeof(FrameTables))) {
        return false;
    }
    auto* const created{reinterpret_cast<FrameTables*>(table_memory.data())};
    const AcTables ac{make_ac_tables()};
    // The wait orders the tables before the kernels of the other slots' streams.
    if (cudaMemcpyAsync(&created->ac, &ac, sizeof(AcTables), cudaMemcpyHostToDevice, stream) !=
            cudaSuccess ||
        !build_llf_dc_terms(created->llf_dc_terms, stream) ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        return false;
    }
    tables = created;
    return true;
}

bool FrameEncoder::State::enqueue_frame(Slot& slot, const InputImage& image,
                                        cudaStream_t input_stream, cudaEvent_t input_consumed,
                                        float distance) {
    // The stages after the front end cover the frame padded to whole blocks.
    const std::size_t width{padded_to_blocks(slot.width)};
    const std::size_t height{padded_to_blocks(slot.height)};
    const std::size_t num_ac{bitstream::ac_group_count(width, height)};
    const std::size_t num_dc{bitstream::dc_group_count(width, height)};
    const std::size_t layout_words{3 * num_ac + 2};

    ArenaCarver measure{0};
    carve_frame_buffers(measure, width, height);
    if (!slot.arena.reserve(measure.size()) || !slot.calibration.reserve(1) ||
        !slot.clustering.reserve(1) || !slot.coeff_orders.reserve(1) ||
        !slot.layout.reserve(layout_words) || !slot.dc_sizes.reserve(num_dc)) {
        return false;
    }
    ArenaCarver carver{reinterpret_cast<std::uintptr_t>(slot.arena.data())};
    slot.device = carve_frame_buffers(carver, width, height);
    const FrameBuffers& d{slot.device};

    // Only `slot.stream` reads the image; the other streams fork from it later.
    if (cudaEventRecord(slot.input_ready, input_stream) != cudaSuccess ||
        cudaStreamWaitEvent(slot.stream, slot.input_ready, 0) != cudaSuccess) {
        return false;
    }
    // The frames' main streams run in submission order: the serial host stage
    // needs the oldest frame first, and frames sharing the GPU would all
    // finish late together.
    if (submitted != 0 &&
        cudaStreamWaitEvent(slot.stream, slots[(submitted - 1) % depth].batch_packed.back(), 0) !=
            cudaSuccess) {
        return false;
    }

    std::optional<InputImage> readable{image};
    if (format_info(image.format).layout == InputLayout::SEMI_PLANAR_420) {
        readable = texture_image(image, width, d.aligned_planes, slot.stream);
        if (!readable) {
            return false;
        }
    }
    slot.input.emplace(*readable, slot.stream);
    if (!slot.input->valid() ||
        !encode_frontend(slot.input->source(), slot.width, slot.height, distance, d.coeffs, d.acs,
                         d.adaptive_field, d.field_histogram, d.quant_field, d.calibration,
                         slot.stream) ||
        (input_consumed != nullptr &&
         cudaEventRecord(input_consumed, slot.stream) != cudaSuccess) ||
        !quantize_residual(tables->llf_dc_terms, d.coeffs, d.acs, d.quant_field, d.calibration,
                           width, height, d.ytox_map, d.ytob_map, d.ac, d.dc, d.nz_exact, d.nz_grid,
                           d.order_stats, slot.stream)) {
        return false;
    }

    // The DC path (DcGroup histograms, prefix codes and sections) runs on its own
    // stream alongside the AC path.
    if (cudaEventRecord(slot.forked, slot.stream) != cudaSuccess ||
        cudaStreamWaitEvent(slot.dc_stream, slot.forked, 0) != cudaSuccess ||
        !dc_group_stats(d.dc, d.quant_field, d.acs, d.ytox_map, d.ytob_map, width, height,
                        d.dc_stats_scratch, d.dc_group_hist, d.fb_pos, d.fbc, slot.dc_stream) ||
        !build_dc_group_blobs_device(width, height, d.dc_group_hist,
                                     d.dc_group_hist + num_dc * AC_HISTOGRAM_SIZE, d.fbc,
                                     d.dc_depth, d.dc_bits, d.am_depth, d.am_bits, d.pre, d.pre_off,
                                     d.pre_bits, d.mid, d.mid_off, d.mid_bits, slot.dc_stream) ||
        !dc_encode_groups(d.dc, width, height, d.quant_field, d.acs, d.ytox_map, d.ytob_map,
                          d.fb_pos, d.fbc, d.dc_depth, d.dc_bits, d.am_depth, d.am_bits, d.pre,
                          d.pre_off, d.pre_bits, d.mid, d.mid_off, d.mid_bits, d.dc_scratch,
                          d.dc_body, section_capacities(width, height).dc_groups, d.dc_sizes,
                          d.dc_offsets, slot.dc_stream) ||
        cudaMemcpyAsync(slot.dc_sizes.data(), d.dc_sizes, num_dc * sizeof(std::uint32_t),
                        cudaMemcpyDeviceToHost, slot.dc_stream) != cudaSuccess ||
        cudaEventRecord(slot.dc_sizes_copied, slot.dc_stream) != cudaSuccess) {
        return false;
    }

    if (!ac_coeff_orders(&tables->ac, d.order_stats, d.coeff_orders, slot.stream) ||
        !ac_build_histogram(d.ac, d.acs, d.nz_grid, d.nz_exact, d.coeff_orders, width, height,
                            d.context_hist, d.chunk_sizes, d.chunk_records, d.token_records,
                            d.ac_counters, arch, slot.stream) ||
        !ac_token_layout(d.chunk_sizes, width, height, d.layout_scratch, d.ac_counters,
                         d.chunk_base, d.layout, d.raw, slot.stream) ||
        !ac_cluster_contexts(&tables->ac, d.context_hist, d.cluster_scratch, d.clustering,
                             slot.stream) ||
        cudaMemcpyAsync(slot.calibration.data(), d.calibration, sizeof(QuantCalibration),
                        cudaMemcpyDeviceToHost, slot.stream) != cudaSuccess ||
        cudaMemcpyAsync(slot.clustering.data(), d.clustering, sizeof(AcClustering),
                        cudaMemcpyDeviceToHost, slot.stream) != cudaSuccess ||
        // The host reads only the Lehmer codes of the orders.
        cudaMemcpyAsync(slot.coeff_orders.data()->lehmer, d.coeff_orders->lehmer,
                        sizeof(CoeffOrders::lehmer), cudaMemcpyDeviceToHost,
                        slot.stream) != cudaSuccess ||
        cudaMemcpyAsync(slot.layout.data(), d.layout, layout_words * sizeof(std::uint32_t),
                        cudaMemcpyDeviceToHost, slot.stream) != cudaSuccess ||
        cudaEventRecord(slot.layout_copied, slot.stream) != cudaSuccess) {
        return false;
    }
    for (std::size_t b{0}; b < AC_BATCHES; ++b) {
        const std::size_t g0{batch_begin(num_ac, b)};
        const std::size_t g1{batch_begin(num_ac, b + 1)};
        if ((g0 != g1 &&
             !ac_pack_tokens(d.token_records, d.chunk_sizes, d.chunk_records, d.chunk_base,
                             d.layout, width, height, d.clustering->context_map, g0, g1, d.entries,
                             d.raw, d.ac_counters, slot.stream)) ||
            cudaEventRecord(slot.batch_packed[b], slot.stream) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

void FrameEncoder::State::drive() {
    // A failure shows in the frames' CUDA calls.
    cudaSetDevice(device);
    std::unique_lock<std::mutex> lock{mutex};
    for (;;) {
        submitted_cv.wait(lock, [this] { return stop || completed != submitted; });
        if (completed == submitted) {
            return;
        }
        const std::uint64_t frame{completed};
        lock.unlock();
        Slot& slot{slots[frame % depth]};
        const EncodeResult result{code_frame(slot, frame)};
        lock.lock();
        slot.result = result;
        ++completed;
        completed_cv.notify_one();
    }
}

void FrameEncoder::State::copy() {
    // A failure shows in the frames' `copies_issued`.
    cudaSetDevice(device);
    std::unique_lock<std::mutex> lock{mutex};
    for (;;) {
        submitted_cv.wait(lock, [this] { return stop || copied != submitted; });
        if (copied == submitted) {
            return;
        }
        Slot& slot{slots[copied % depth]};
        lock.unlock();
        const bool issued{issue_copies(slot)};
        lock.lock();
        slot.copies_issued = issued;
        ++copied;
        copied_cv.notify_one();
    }
}

// Enqueues the copies of the slot's AC token batches once its token layout has
// landed. False on a CUDA error.
bool FrameEncoder::State::issue_copies(Slot& slot) {
    if (cudaEventSynchronize(slot.layout_copied) != cudaSuccess) {
        return false;
    }
    const std::size_t num_ac{bitstream::ac_group_count(slot.width, slot.height)};
    const std::uint32_t* const token_offset{slot.layout.data()};
    const std::uint32_t* const raw_offset{token_offset + num_ac + 1};
    // One raw word past the last group's: the coder may read it.
    if (!slot.entries.reserve(token_offset[num_ac]) || !slot.raw.reserve(raw_offset[num_ac] + 1)) {
        return false;
    }
    for (std::size_t b{0}; b < AC_BATCHES; ++b) {
        const std::size_t g0{batch_begin(num_ac, b)};
        const std::size_t g1{batch_begin(num_ac, b + 1)};
        const std::size_t num_tokens{token_offset[g1] - token_offset[g0]};
        const std::size_t num_raw{raw_offset[g1] - raw_offset[g0]};
        if (cudaStreamWaitEvent(copy_stream, slot.batch_packed[b], 0) != cudaSuccess ||
            (num_tokens != 0 &&
             cudaMemcpyAsync(slot.entries.data() + token_offset[g0],
                             slot.device.entries + token_offset[g0],
                             num_tokens * sizeof(std::uint16_t), cudaMemcpyDeviceToHost,
                             copy_stream) != cudaSuccess) ||
            (num_raw != 0 &&
             cudaMemcpyAsync(slot.raw.data() + raw_offset[g0], slot.device.raw + raw_offset[g0],
                             num_raw * sizeof(std::uint64_t), cudaMemcpyDeviceToHost,
                             copy_stream) != cudaSuccess) ||
            cudaEventRecord(slot.batch_copied[b], copy_stream) != cudaSuccess) {
            // Ends the copies enqueued so far for Slot::wait_idle.
            cudaEventRecord(slot.batch_copied.back(), copy_stream);
            return false;
        }
    }
    return true;
}

// Waits until the copy thread has handled `frame`, in `slot`; whether its copies
// were enqueued.
bool FrameEncoder::State::await_copies(const Slot& slot, std::uint64_t frame) {
    std::unique_lock<std::mutex> lock{mutex};
    copied_cv.wait(lock, [this, frame] { return copied > frame; });
    return slot.copies_issued;
}

// Waits for the first of the AC batches not yet released (`released` of them
// are) to land, then releases the AC groups of all the batches landed by then
// to `queue`, longest groups first. False on a CUDA error.
bool FrameEncoder::State::release_batches(Slot& slot, bitstream::StreamQueue& queue,
                                          std::size_t& released) {
    const std::size_t num_ac{queue.num_streams};
    if (cudaEventSynchronize(slot.batch_copied[released]) != cudaSuccess) {
        return false;
    }
    ++released;
    for (cudaError_t status{}; released < AC_BATCHES; ++released) {
        status = cudaEventQuery(slot.batch_copied[released]);
        if (status == cudaErrorNotReady) {
            break;
        }
        if (status != cudaSuccess) {
            return false;
        }
    }
    const std::size_t begin{queue.ready.load(std::memory_order_relaxed)};
    const std::size_t end{batch_begin(num_ac, released)};
    std::iota(order.begin() + static_cast<std::ptrdiff_t>(begin),
              order.begin() + static_cast<std::ptrdiff_t>(end), begin);
    std::stable_sort(order.begin() + static_cast<std::ptrdiff_t>(begin),
                     order.begin() + static_cast<std::ptrdiff_t>(end),
                     [&](std::size_t a, std::size_t b) {
                         return streams[a].num_tokens > streams[b].num_tokens;
                     });
    queue.ready.store(end, std::memory_order_release);
    return true;
}

EncodeResult FrameEncoder::State::code_frame(Slot& slot, std::uint64_t frame) {
    const std::size_t width{slot.width};
    const std::size_t height{slot.height};
    const std::size_t num_ac{bitstream::ac_group_count(width, height)};
    const std::size_t num_dc{bitstream::dc_group_count(width, height)};
    const SectionCapacities caps{section_capacities(width, height)};

    if (cudaEventSynchronize(slot.layout_copied) != cudaSuccess) {
        // The slot may be reused only once the copy thread is done with it.
        await_copies(slot, frame);
        return ENCODE_FAILED;
    }
    const QuantCalibration& calibration{*slot.calibration.data()};
    const std::vector<std::uint8_t> dc_global{bitstream::build_dc_global(
        bitstream::QuantParams{calibration.global_scale, calibration.quant_dc})};

    const std::uint32_t* const token_offset{slot.layout.data()};
    const std::uint32_t* const raw_offset{token_offset + num_ac + 1};
    const std::uint32_t* const raw_bits{raw_offset + num_ac + 1};
    bitstream::AcGlobalBuilder tables{*slot.clustering.data(), *slot.coeff_orders.data(), num_ac,
                                      code};
    streams.resize(num_ac);
    order.resize(num_ac);
    coded.assign(num_ac, bitstream::CodedStream{});
    slot_end.resize(num_ac);
    ac_offsets.resize(num_ac);
    std::size_t slot_total{0};
    for (std::size_t g{0}; g < num_ac; ++g) {
        // The data pointers are set once the copy thread has reserved the buffers.
        streams[g] = bitstream::TokenStream{.num_tokens = token_offset[g + 1] - token_offset[g],
                                            .raw_bits = raw_bits[g]};
        slot_total += bitstream::coded_stream_capacity_words(streams[g]);
        slot_end[g] = slot_total;
    }
    if (slot_words.size() < slot_total) {
        slot_words.resize(slot_total);
    }
    bitstream::StreamQueue queue{};
    queue.streams = streams.data();
    queue.num_streams = num_ac;
    queue.order = order.data();
    queue.slot_words = slot_words.data();
    queue.slot_end = slot_end.data();
    queue.coded = coded.data();
    // A coder waiting for its stream, on any pool thread, releases the batches
    // landed by then, after blocking until the next one lands; the others yield
    // meanwhile.
    std::mutex release_mutex;
    std::size_t released{0};
    queue.await_release = [&](std::size_t k) {
        const std::unique_lock<std::mutex> lock{release_mutex, std::try_to_lock};
        if (!lock.owns_lock()) {
            std::this_thread::yield();
            return;
        }
        if (queue.ready.load(std::memory_order_acquire) <= k &&
            (cudaSetDevice(device) != cudaSuccess || !release_batches(slot, queue, released))) {
            queue.cancelled.store(true, std::memory_order_release);
        }
    };

    std::atomic<std::size_t> next_table{0};
    std::atomic<std::size_t> tables_done{0};
    std::atomic<bool> code_ready{false};
    std::vector<std::uint8_t> ac_global{};
    std::atomic<std::size_t> coders_done{0};
    std::atomic<Placement> placement{Placement::PENDING};
    std::mutex placement_mutex;
    std::condition_variable placement_cv;
    const auto set_placement = [&](Placement p) {
        placement.store(p, std::memory_order_release);
        // A waiter checks `placement` under the mutex before it blocks.
        {
            const std::lock_guard<std::mutex> lock{placement_mutex};
        }
        placement_cv.notify_all();
    };
    std::atomic<std::size_t> next_placed{0};
    EncodeResult result{ENCODE_FAILED};
    const std::size_t num_threads{pool.size()};

    // All threads build the context map, the longest job, first, the
    // coefficient orders and the clusters' ANS tables, then thread 0 completes the AcGlobal; all
    // threads code the AC groups as their batches land, then thread 0 fetches the DcGroups; once
    // all are done it lays out the file, and every thread places a share of the AC groups.
    pool.run([&](std::size_t t) {
        for (std::size_t c{next_table.fetch_add(1, std::memory_order_relaxed)};
             c < tables.num_clusters() + 2;
             c = next_table.fetch_add(1, std::memory_order_relaxed)) {
            if (c == 0) {
                tables.build_context_map();
            } else if (c == 1) {
                tables.build_coeff_orders();
            } else {
                tables.build_cluster(c - 2);
            }
        }
        tables_done.fetch_add(1, std::memory_order_acq_rel);
        if (t == 0) {
            while (tables_done.load(std::memory_order_acquire) != num_threads) {
                std::this_thread::yield();
            }
            ac_global = tables.finish();
            if (await_copies(slot, frame)) {
                for (std::size_t g{0}; g < num_ac; ++g) {
                    streams[g].entries = slot.entries.data() + token_offset[g];
                    streams[g].raw = slot.raw.data() + raw_offset[g];
                }
            } else {
                queue.cancelled.store(true, std::memory_order_release);
            }
            code_ready.store(true, std::memory_order_release);
        } else {
            while (!code_ready.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
        }
        bitstream::code_token_streams(code, queue);
        coders_done.fetch_add(1, std::memory_order_acq_rel);
        if (t != 0) {
            // Thread 0 lays out the file after its waits for the DC sections,
            // which can take far longer than a wake-up.
            const Clock::time_point spin_end{Clock::now() + PLACEMENT_SPIN};
            while (placement.load(std::memory_order_acquire) == Placement::PENDING &&
                   Clock::now() < spin_end) {
                std::this_thread::yield();
            }
            std::unique_lock<std::mutex> lock{placement_mutex};
            placement_cv.wait(lock, [&] {
                return placement.load(std::memory_order_acquire) != Placement::PENDING;
            });
        } else {
            bool dc_ok{!queue.cancelled.load(std::memory_order_acquire) &&
                       cudaEventSynchronize(slot.dc_sizes_copied) == cudaSuccess};
            std::size_t dc_total{0};
            if (dc_ok) {
                // The DC encoder skips sections over its capacity without failing.
                dc_total = std::accumulate(slot.dc_sizes.data(), slot.dc_sizes.data() + num_dc,
                                           std::size_t{0});
                dc_ok = dc_total <= caps.dc_groups && slot.dc_body.reserve(dc_total) &&
                        cudaMemcpyAsync(slot.dc_body.data(), slot.device.dc_body, dc_total,
                                        cudaMemcpyDeviceToHost, slot.dc_stream) == cudaSuccess &&
                        cudaEventRecord(slot.dc_body_copied, slot.dc_stream) == cudaSuccess;
            }
            while (coders_done.load(std::memory_order_acquire) != num_threads) {
                std::this_thread::yield();
            }
            if (!dc_ok || cudaEventSynchronize(slot.dc_body_copied) != cudaSuccess) {
                set_placement(Placement::SKIP);
                return;
            }
            section_sizes.clear();
            section_sizes.push_back(static_cast<std::uint32_t>(dc_global.size()));
            section_sizes.insert(section_sizes.end(), slot.dc_sizes.data(),
                                 slot.dc_sizes.data() + num_dc);
            section_sizes.push_back(static_cast<std::uint32_t>(ac_global.size()));
            std::size_t ac_total{0};
            for (const bitstream::CodedStream& c : coded) {
                section_sizes.push_back(static_cast<std::uint32_t>(c.size_bytes()));
                ac_total += c.size_bytes();
            }
            const std::vector<std::uint8_t> head{bitstream::build_codestream_head(
                static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height),
                section_sizes)};
            const std::size_t codestream_size{head.size() + dc_global.size() + dc_total +
                                              ac_global.size() + ac_total};
            const std::vector<std::uint8_t> framing{bitstream::container_framing(codestream_size)};
            const std::size_t file_size{framing.size() + codestream_size};
            if (file_size > slot.out_capacity) {
                result = EncodeResult{EncodeStatus::BUFFER_TOO_SMALL, file_size};
                set_placement(Placement::SKIP);
                return;
            }
            std::uint8_t* at{std::copy(framing.begin(), framing.end(), slot.out_file)};
            at = std::copy(head.begin(), head.end(), at);
            at = std::copy(dc_global.begin(), dc_global.end(), at);
            std::memcpy(at, slot.dc_body.data(), dc_total);
            at = std::copy(ac_global.begin(), ac_global.end(), at + dc_total);
            std::size_t offset{static_cast<std::size_t>(at - slot.out_file)};
            for (std::size_t g{0}; g < num_ac; ++g) {
                ac_offsets[g] = offset;
                offset += coded[g].size_bytes();
            }
            result = EncodeResult{EncodeStatus::OK, file_size};
            set_placement(Placement::PLACE);
        }
        if (placement.load(std::memory_order_acquire) == Placement::PLACE) {
            for (std::size_t g{next_placed.fetch_add(1, std::memory_order_relaxed)}; g < num_ac;
                 g = next_placed.fetch_add(1, std::memory_order_relaxed)) {
                bitstream::place_coded_stream(coded[g], slot.out_file + ac_offsets[g]);
            }
        }
    });

    return result;
}

FrameEncoder::FrameEncoder(std::int32_t device_ordinal, GpuArch arch, std::size_t worker_threads,
                           std::size_t pipeline_depth)
    : state_{std::make_unique<State>(device_ordinal, arch, worker_threads, pipeline_depth)} {
    assert(pipeline_depth >= 1);
}

FrameEncoder::~FrameEncoder() = default;

std::size_t FrameEncoder::pipeline_depth() const {
    return state_->depth;
}

std::size_t FrameEncoder::in_flight() const {
    const std::lock_guard<std::mutex> lock{state_->mutex};
    return static_cast<std::size_t>(state_->submitted - state_->received);
}

bool FrameEncoder::submit(const InputImage& image, cudaStream_t input_stream,
                          cudaEvent_t input_consumed, float distance, std::uint8_t* out_file,
                          std::size_t out_capacity) {
    assert(in_flight() < pipeline_depth());
    State& s{*state_};
    if (bitstream::ac_group_count(image.width, image.height) <= 1) {
        return false;
    }
    Slot& slot{s.slots[s.submitted % s.depth]};
    // The slot's previous frame has completed, but after a failure its device
    // work may still be running.
    if (cudaSetDevice(s.device) != cudaSuccess || !s.init_copy_stream() || !slot.init() ||
        !s.init_tables(slot.stream) || !slot.wait_idle()) {
        return false;
    }
    slot.width = image.width;
    slot.height = image.height;
    slot.out_file = out_file;
    slot.out_capacity = out_capacity;
    if (!s.enqueue_frame(slot, image, input_stream, input_consumed, distance)) {
        return false;
    }
    {
        const std::lock_guard<std::mutex> lock{s.mutex};
        ++s.submitted;
    }
    s.submitted_cv.notify_all();
    return true;
}

EncodeResult FrameEncoder::receive() {
    assert(in_flight() > 0);
    State& s{*state_};
    std::unique_lock<std::mutex> lock{s.mutex};
    s.completed_cv.wait(lock, [&s] { return s.completed != s.received; });
    const EncodeResult result{s.slots[s.received % s.depth].result};
    ++s.received;
    return result;
}

}  // namespace cujpegxl
