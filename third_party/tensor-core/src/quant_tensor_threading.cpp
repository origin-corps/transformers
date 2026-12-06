#include "quant_tensor_threading.h"
#include <mutex>

std::mutex quant_tensor_critical_section_mutex;

void quant_tensor_critical_section_start() {
    quant_tensor_critical_section_mutex.lock();
}

void quant_tensor_critical_section_end(void) {
    quant_tensor_critical_section_mutex.unlock();
}
