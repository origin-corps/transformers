# Fusion-native backend (new this wave): Tenstorrent registration stub.
# HONESTY: STUB-UNVERIFIED. Tenstorrent devices (Tensix cores) are
# programmed through the TT-Metal stack, a device-kernel model quite
# different from tensor-op dispatch; no TT-Metal execution path is
# implemented in tenstorrent-backend.cpp, and a real backend would be a
# kernel-porting project, not a registration exercise. This file only
# probes for the SDK detection points below; when they are absent the
# configure fails cleanly (never a crash, never a fake-success). Even
# when the detection points are found, this wave builds only the
# registration stub, whose operations loud-fail by operation name.
# Detection points (provisional search locations, not a verified SDK
# contract): QUANT_TENSOR_TENSTORRENT_ROOT cache variable, or
# TENSTORRENT_ROOT / TT_METAL_HOME environment variables, containing a
# TT-Metal runtime header and library.

if (NOT DEFINED QUANT_TENSOR_TENSTORRENT_ROOT OR QUANT_TENSOR_TENSTORRENT_ROOT STREQUAL "")
    if (DEFINED ENV{TENSTORRENT_ROOT})
        set(QUANT_TENSOR_TENSTORRENT_ROOT "$ENV{TENSTORRENT_ROOT}")
    elseif (DEFINED ENV{TT_METAL_HOME})
        set(QUANT_TENSOR_TENSTORRENT_ROOT "$ENV{TT_METAL_HOME}")
    endif()
endif()

find_path(QUANT_TENSOR_TENSTORRENT_INCLUDE_DIR
    NAMES tt_metal.hpp tt_metal/host_api.hpp
    HINTS ${QUANT_TENSOR_TENSTORRENT_ROOT}/include ${QUANT_TENSOR_TENSTORRENT_ROOT}
    )
find_library(QUANT_TENSOR_TENSTORRENT_LIBRARY
    NAMES tt_metal tt_metalium
    HINTS ${QUANT_TENSOR_TENSTORRENT_ROOT}/lib ${QUANT_TENSOR_TENSTORRENT_ROOT}
    )

if (NOT QUANT_TENSOR_TENSTORRENT_INCLUDE_DIR OR NOT QUANT_TENSOR_TENSTORRENT_LIBRARY)
    message(FATAL_ERROR
        "Tenstorrent backend stub/unverified: TT-Metal stack not found under QUANT_TENSOR_TENSTORRENT_ROOT='${QUANT_TENSOR_TENSTORRENT_ROOT}' "
        "(no TT-Metal runtime header / library). Set QUANT_TENSOR_TENSTORRENT_ROOT or TT_METAL_HOME to a TT-Metal installation. "
        "Even then this backend builds only a registration stub whose ops loud-fail by name; no Tenstorrent compute is claimed.")
endif()

message(WARNING
    "Tenstorrent backend: TT-Metal detection points found (include=${QUANT_TENSOR_TENSTORRENT_INCLUDE_DIR}, library=${QUANT_TENSOR_TENSTORRENT_LIBRARY}), "
    "but this wave ships a registration stub only; operations loud-fail by name and no training/inference support is claimed.")

quant_tensor_add_backend_library(quant-tensor-tenstorrent
                         tenstorrent-backend.cpp
                        )
# Intentionally not linked: the stub translation unit calls no TT-Metal
# symbols. Linking the SDK would imply an execution path that does not exist.
