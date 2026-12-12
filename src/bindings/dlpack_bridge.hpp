#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <pybind11/pybind11.h>

// STRICT ARCHITECTURE BOUNDARY: depend only on solver interfaces (zero CUDA headers).
#include "core/batched_solver_interface.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::bindings {

namespace py = pybind11;

static_assert(std::is_same_v<Scalar, float>,
              "DLPack bridge assumes aero_rl::Scalar is 32-bit IEEE float.");

// Standard DLPack v0 C ABI (inlined for zero external third-party dependencies).
// Binary-compatible with NumPy (np.from_dlpack) and PyTorch (torch.from_dlpack).
enum DLDeviceType : std::int32_t {
    kDLCPU = 1,
    kDLCUDA = 2,
};

enum DLDataTypeCode : std::uint8_t {
    kDLInt = 0U,
    kDLUInt = 1U,
    kDLFloat = 2U,
};

struct DLDevice {
    DLDeviceType device_type;
    std::int32_t device_id;
};

struct DLDataType {
    std::uint8_t code;
    std::uint8_t bits;
    std::uint16_t lanes;
};

struct DLTensor {
    void* data;
    DLDevice device;
    std::int32_t ndim;
    DLDataType dtype;
    std::int64_t* shape;
    std::int64_t* strides;
    std::uint64_t byte_offset;
};

struct DLManagedTensor {
    DLTensor dl_tensor;
    void* manager_ctx;
    void (*deleter)(DLManagedTensor* self);
};

static_assert(sizeof(DLDevice) == 8 && sizeof(DLDataType) == 4,
              "DLPack ABI struct sizes do not match specification.");

// Single heap allocation bundling DLManagedTensor metadata (up to 4D: (B, nz, ny, nx)) and a
// strong Python reference to the owning solver so underlying CPU/CUDA buffers outlive `del solver`.
struct DlPackContext {
    DLManagedTensor managed{};
    std::int64_t shape[4]{};
    std::int64_t strides[4]{};
    PyObject* owner = nullptr;
};

[[noreturn]] inline void throw_buffer_error(const char* message) {
    PyErr_SetString(PyExc_BufferError, message);
    throw py::error_already_set();
}

inline void dlpack_deleter(DLManagedTensor* self) {
    if (self == nullptr) {
        return;
    }
    auto* ctx = static_cast<DlPackContext*>(self->manager_ctx);
    if (ctx == nullptr) {
        return;
    }
    // Consumer frameworks (e.g., PyTorch C++ ATen) may destroy a tensor on a background thread
    // without holding the GIL, or during/after interpreter teardown. Guard with Py_IsInitialized
    // and acquire the GIL before releasing the owning Python solver reference.
    if (ctx->owner != nullptr && Py_IsInitialized() != 0) {
        py::gil_scoped_acquire gil;
        Py_DECREF(ctx->owner);
        ctx->owner = nullptr;
    }
    delete ctx;
}

inline void dlpack_capsule_destructor(PyObject* capsule) {
    // Per DLPack protocol, a consumer renames the capsule from "dltensor" to "used_dltensor"
    // upon taking ownership. If still named "dltensor", nobody consumed it, so we clean it up.
    if (PyCapsule_IsValid(capsule, "dltensor") == 0) {
        return;
    }
    auto* managed = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(capsule, "dltensor"));
    if (managed != nullptr && managed->deleter != nullptr) {
        managed->deleter(managed);
    }
}

template <typename SolverT>
inline void sync_stream_for_dlpack(
    const SolverT& solver,
    DeviceType device,
    const py::object& stream) {
    if (device == DeviceType::CPU) {
        if (!stream.is_none()) {
            throw py::value_error("DLPack stream must be None for CPU tensors.");
        }
        return;
    }
    if (stream.is_none()) {
        solver.sync_for_external_stream(0);
        return;
    }
    if (!py::isinstance<py::int_>(stream) || py::isinstance<py::bool_>(stream)) {
        throw py::type_error("DLPack stream must be an int or None.");
    }
    const auto stream_val = stream.cast<std::int64_t>();
    if (stream_val == -1) {
        return; // DLPack convention: -1 explicitly requests no stream synchronization.
    }
    if (stream_val <= 0) {
        throw py::value_error(
            "Invalid CUDA DLPack stream: 0 and values < -1 are disallowed by DLPack.");
    }
    solver.sync_for_external_stream(static_cast<std::uintptr_t>(stream_val));
}

inline py::capsule make_dlpack_capsule(
    const Scalar* data,
    DeviceType device,
    int device_id,
    std::int32_t ndim,
    const std::array<std::int64_t, 4>& shape,
    const std::array<std::int64_t, 4>& strides,
    const py::object& owner) {
    auto* ctx = new DlPackContext{};
    DLTensor& tensor = ctx->managed.dl_tensor;
    // DLPack C ABI requires non-const void*; exported solver fields remain logically read-only.
    tensor.data = const_cast<Scalar*>(data);
    tensor.device = DLDevice{
        (device == DeviceType::CUDA) ? kDLCUDA : kDLCPU,
        static_cast<std::int32_t>(device_id),
    };
    tensor.ndim = ndim;
    for (std::int32_t d = 0; d < ndim; ++d) {
        ctx->shape[d] = shape[static_cast<std::size_t>(d)];
        ctx->strides[d] = strides[static_cast<std::size_t>(d)];
    }
    tensor.dtype = DLDataType{kDLFloat, static_cast<std::uint8_t>(sizeof(Scalar) * 8), 1};
    tensor.shape = ctx->shape;
    tensor.strides = ctx->strides;
    tensor.byte_offset = 0;

    ctx->managed.manager_ctx = ctx;
    ctx->managed.deleter = &dlpack_deleter;
    Py_INCREF(owner.ptr());
    ctx->owner = owner.ptr();

    PyObject* cap = PyCapsule_New(&ctx->managed, "dltensor", &dlpack_capsule_destructor);
    if (cap == nullptr) {
        dlpack_deleter(&ctx->managed);
        throw py::error_already_set();
    }
    return py::reinterpret_steal<py::capsule>(cap);
}

// Lightweight Python Array API DLPack producer wrapping either a single-instance FieldView
// ((ny, nx) / (nz, ny, nx)) or a BatchedFieldView ((B, ny, nx) / (B, nz, ny, nx)).
// Retains a strong reference to the Python solver so buffers remain valid while exported.
class DeviceFieldView {
public:
    DeviceFieldView(FieldView view, int device_id, py::object owner)
        : data_(view.data),
          device_(view.device),
          device_id_(device_id),
          is_batched_(false),
          owner_(std::move(owner)) {
        if (data_ == nullptr) {
            throw std::runtime_error("DeviceFieldView data pointer is null.");
        }
        const auto nx = static_cast<std::int64_t>(view.nx);
        const auto ny = static_cast<std::int64_t>(view.ny);
        const auto nz = static_cast<std::int64_t>(view.nz);
        if (view.nz > 1) {
            ndim_ = 3;
            shape_ = {nz, ny, nx, 0};
            strides_ = {ny * nx, nx, 1, 0};
        } else {
            ndim_ = 2;
            shape_ = {ny, nx, 0, 0};
            strides_ = {nx, 1, 0, 0};
        }
    }

    DeviceFieldView(BatchedFieldView view, int device_id, py::object owner)
        : data_(view.data),
          device_(view.device),
          device_id_(device_id),
          is_batched_(true),
          owner_(std::move(owner)) {
        if (data_ == nullptr) {
            throw std::runtime_error("DeviceFieldView data pointer is null.");
        }
        const auto b = static_cast<std::int64_t>(view.batch_size);
        const auto nx = static_cast<std::int64_t>(view.nx);
        const auto ny = static_cast<std::int64_t>(view.ny);
        const auto nz = static_cast<std::int64_t>(view.nz);
        if (view.nz > 1) {
            ndim_ = 4;
            shape_ = {b, nz, ny, nx};
            strides_ = {nz * ny * nx, ny * nx, nx, 1};
        } else {
            ndim_ = 3;
            shape_ = {b, ny, nx, 0};
            strides_ = {ny * nx, nx, 1, 0};
        }
    }

    [[nodiscard]] py::tuple shape() const {
        py::tuple out(static_cast<std::size_t>(ndim_));
        for (std::int32_t d = 0; d < ndim_; ++d) {
            out[static_cast<std::size_t>(d)] = shape_[static_cast<std::size_t>(d)];
        }
        return out;
    }

    [[nodiscard]] DeviceType device() const noexcept { return device_; }
    [[nodiscard]] int device_id() const noexcept { return device_id_; }
    [[nodiscard]] std::uintptr_t data_ptr() const noexcept {
        return reinterpret_cast<std::uintptr_t>(data_);
    }

    [[nodiscard]] py::tuple dlpack_device() const {
        const int type_code = (device_ == DeviceType::CUDA) ? kDLCUDA : kDLCPU;
        return py::make_tuple(type_code, device_id_);
    }

    [[nodiscard]] py::capsule dlpack(
        const py::object& stream,
        const py::object& max_version,
        const py::object& dl_device,
        const py::object& copy) const {
        (void)max_version;
        validate_dlpack_options(dl_device, copy);
        if (is_batched_) {
            sync_stream_for_dlpack(owner_.cast<const IBatchedSolver&>(), device_, stream);
        } else {
            sync_stream_for_dlpack(owner_.cast<const ISolver&>(), device_, stream);
        }
        return make_dlpack_capsule(
            data_, device_, device_id_, ndim_, shape_, strides_, owner_);
    }

private:
    void validate_dlpack_options(const py::object& dl_device, const py::object& copy) const {
        if (!copy.is_none() && copy.cast<bool>()) {
            throw_buffer_error("DeviceFieldView is zero-copy only; copy=True is not supported.");
        }
        if (!dl_device.is_none()) {
            const auto req = dl_device.cast<py::tuple>();
            const int expected = (device_ == DeviceType::CUDA) ? kDLCUDA : kDLCPU;
            if (req.size() != 2 || req[0].cast<int>() != expected ||
                req[1].cast<int>() != device_id_) {
                throw_buffer_error("DeviceFieldView does not support cross-device DLPack copy.");
            }
        }
    }

    const Scalar* data_ = nullptr;
    DeviceType device_ = DeviceType::CPU;
    int device_id_ = 0;
    std::int32_t ndim_ = 0;
    std::array<std::int64_t, 4> shape_{};
    std::array<std::int64_t, 4> strides_{};
    bool is_batched_ = false;
    py::object owner_;
};

} // namespace aero_rl::bindings
