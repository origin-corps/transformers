# Fusion-native backend (new this wave): IGPU_SHARED thin registration.
# HONESTY: THIN REGISTRATION + STUB IN TENSOR-CORE. The real implementation
# lives in the quant engine (src/backend/igpu_zero_copy.cpp + IGPUSharedBackend in src/backend/backend.cpp); this directory registers the
# name in tensor-core only and implements no execution path of its own.
# No external SDK is probed here because the stub translation unit calls no
# vendor API; building this target therefore succeeds host-side and proves
# only that the registration compiles and links. Operations loud-fail by
# name and no training/inference support is claimed for this registration.

message(WARNING
    "IGPU_SHARED backend: building thin registration stub only; the real implementation is in the quant engine (src/backend/igpu_zero_copy.cpp + IGPUSharedBackend in src/backend/backend.cpp) "
    "and is not duplicated or wired into the tensor-core scheduler here; ops loud-fail by name.")

quant_tensor_add_backend_library(quant-tensor-igpu-shared
                         igpu-shared-backend.cpp
                        )
