#pragma once

#include "scorer_base.h"
#include <unordered_map>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace infer_router {

class ScorerPluginManager {
public:
    using FactoryFunc = std::function<ScorerPtr()>;

    static ScorerPluginManager& GetInstance() {
        static ScorerPluginManager instance;
        return instance;
    }

    void RegisterScorer(const std::string& type, FactoryFunc factory) {
        factories_[type] = std::move(factory);
    }

    ScorerPtr CreateScorer(const std::string& type) const {
        auto it = factories_.find(type);
        if (it != factories_.end()) {
            return it->second();
        }
        return nullptr;
    }

    bool HasScorer(const std::string& type) const {
        return factories_.find(type) != factories_.end();
    }

    std::vector<std::string> ListScorers() const {
        std::vector<std::string> types;
        for (const auto& [type, _] : factories_) {
            types.push_back(type);
        }
        return types;
    }

private:
    ScorerPluginManager() = default;
    ~ScorerPluginManager() = default;

    ScorerPluginManager(const ScorerPluginManager&) = delete;
    ScorerPluginManager& operator=(const ScorerPluginManager&) = delete;

    std::unordered_map<std::string, FactoryFunc> factories_;
};

template<typename T>
class ScorerRegistrar {
public:
    explicit ScorerRegistrar(const std::string& type) {
        ScorerPluginManager::GetInstance().RegisterScorer(type, []() {
            return std::make_unique<T>();
        });
    }
};

#define REGISTER_SCORER(Type, Name) \
    static ScorerRegistrar<Type> _scorer_registrar_##Type(Name)

}
