#include "ring_attn.h"

#include "internal.h"

namespace ringattn {

int default_threads() { return detail::hardware_threads(); }

const char* version() { return "1.0.0"; }

}  // namespace ringattn
