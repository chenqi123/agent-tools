#pragma once

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <memory>
#include "scorers/composite_scorer.h"
#include "scorers/scorer_utils.h"
#include "scorers/worker_info.h"

namespace py = pybind11;

PYBIND11_MODULE(infer_router_python, m) {
    m.doc() = "Infer Router Python bindings";

    py::class_<infer_router::CompositeScorer, std::shared_ptr<infer_router::CompositeScorer>>(m, "CompositeScorer")
        .def(py::init<const std::string&>(), py::arg("config_json"), "Create a CompositeScorer with given config JSON")
        .def("score", &infer_router::CompositeScorer::Score, py::arg("workers_json"), "Score workers")
        .def("score_normalized", &infer_router::CompositeScorer::ScoreNormalized, py::arg("workers_json"), "Score workers with normalized result")
        .def("list_scorers", &infer_router::CompositeScorer::ListScorers, "List all registered scorer types");
}
