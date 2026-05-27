#pragma once

#include <string>

namespace infer_router {

struct WorkerScore {
    std::string worker_id;
    double score = 0.0;
};

}
