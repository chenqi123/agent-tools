#include "latency_config.h"

namespace infer_router {

const LatencyConfig& DefaultLatencyConfig() {
    static LatencyConfig instance;
    return instance;
}

}
