#pragma once

#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <pybind11/pybind11.h>

// STRICT ARCHITECTURE BOUNDARY: depend only on solver_interface.hpp (zero CUDA headers).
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

// Single heap allocation bundling DLManagedTensor metadata and a strong Python reference to
// the owning ISolver instance so underlying CPU/CUDA buffers outlive `del solver`.
struct DlPackContext {
    DLManagedTensor managed{};
    std::int64_t shape[3]{};
    std::int64_t strides[3]{};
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
    // and acquire the GIL before releasing the owning Python ISolver reference.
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

inline void sync_stream_for_dlpack(
    const ISolver& solver,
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

inline std::int32_t fill_shape_and_strides(DlPackContext& ctx, const FieldView& view) noexcept {
    const auto nx = static_cast<std::int64_t>(view.nx);
    const auto ny = static_cast<std::int64_t>(view.ny);
    const auto nz = static_cast<std::int64_t>(view.nz);
    // DLPack strides are expressed in elements (unlike NumPy byte strides).
    if (view.nz > 1) {
        ctx.shape[0] = nz;
        ctx.shape[1] = ny;
        ctx.shape[2] = nx;
        ctx.strides[0] = ny * nx;
        ctx.strides[1] = nx;
        ctx.strides[2] = 1;
        return 3;
    }
    ctx.shape[0] = ny;
    ctx.shape[1] = nx;
    ctx.strides[0] = nx;
    ctx.strides[1] = 1;
    return 2;
}

inline py::capsule make_dlpack_capsule(
    const FieldView& view, int device_id, const py::object& owner) {
    auto* ctx = new DlPackContext{};
    DLTensor& tensor = ctx->managed.dl_tensor;
    // DLPack C ABI requires non-const void*; exported solver fields remain logically read-only.
    tensor.data = const_cast<Scalar*>(view.data);
    tensor.device = DLDevice{
        (view.device == DeviceType::CUDA) ? kDLCUDA : kDLCPU,
        static_cast<std::int32_t>(device_id),
    };
    tensor.ndim = fill_shape_and_strides(*ctx, view);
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

// Lightweight Python Array API DLPack producer wrapping a native-device FieldView.
// Retains a strong reference to the Python ISolver so buffers remain valid while exported.
class DeviceFieldView {
public:
    DeviceFieldView(FieldView view, int device_id, py::object owner)
        : view_(view), device_id_(device_id), owner_(std::move(owner)) {
        if (view_.data == nullptr) {
            throw std::runtime_error("DeviceFieldView data pointer is null.");
        }
    }

    [[nodiscard]] py::tuple shape() const {
        if (view_.nz > 1) {
            return py::make_tuple(view_.nz, view_.ny, view_.nx);
        }
        return py::make_tuple(view_.ny, view_.nx);
    }

    [[nodiscard]] DeviceType device() const noexcept { return view_.device; }
    [[nodiscard]] int device_id() const noexcept { return device_id_; }
    [[nodiscard]] std::uintptr_t data_ptr() const noexcept {
        return reinterpret_cast<std::uintptr_t>(view_.data);
    }

    [[nodiscard]] py::tuple dlpack_device() const {
        const int type_code = (view_.device == DeviceType::CUDA) ? kDLCUDA : kDLCPU;
        return py::make_tuple(type_code, device_id_);
    }

    [[nodiscard]] py::capsule dlpack(
        const py::object& stream,
        const py::object& max_version,
        const py::object& dl_device,
        const py::object& copy) const {
        (void)max_version;
        validate_dlpack_options(dl_device, copy);
        const auto& solver = owner_.cast<const ISolver&>();
        sync_stream_for_dlpack(solver, view_.device, stream);
        return make_dlpack_capsule(view_, device_id_, owner_);
    }

private:
    void validate_dlpack_options(const py::object& dl_device, const py::object& copy) const {
        if (!copy.is_none() && copy.cast<bool>()) {
            throw_buffer_error("DeviceFieldView is zero-copy only; copy=True is not supported.");
        }
        if (!dl_device.is_none()) {
            const auto req = dl_device.cast<py::tuple>();
            const int expected = (view_.device == DeviceType::CUDA) ? kDLCUDA : kDLCPU;
            if (req.size() != 2 || req[0].cast<int>() != expected ||
                req[1].cast<int>() != device_id_) {
                throw_buffer_error("DeviceFieldView does not support cross-device DLPack copy.");
            }
        }
    }

    FieldView view_;
    int device_id_ = 0;
    py::object owner_;
};

} // namespace aero_rl::bindings
