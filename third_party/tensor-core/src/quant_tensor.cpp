#include "quant_tensor_impl.h"

#include <cstdlib>
#include <exception>

static std::terminate_handler previous_terminate_handler;

QUANT_TENSOR_NORETURN static void quant_tensor_uncaught_exception() {
    quant_tensor_print_backtrace();
    if (previous_terminate_handler) {
        previous_terminate_handler();
    }
    abort(); // unreachable unless previous_terminate_handler was nullptr
}

static bool quant_tensor_uncaught_exception_init = []{
    const char * QUANT_TENSOR_NO_BACKTRACE = getenv("QUANT_TENSOR_NO_BACKTRACE");
    if (QUANT_TENSOR_NO_BACKTRACE) {
        return false;
    }
    const auto prev{std::get_terminate()};
    QUANT_TENSOR_ASSERT(prev != quant_tensor_uncaught_exception);
    previous_terminate_handler = prev;
    std::set_terminate(quant_tensor_uncaught_exception);
    return true;
}();
