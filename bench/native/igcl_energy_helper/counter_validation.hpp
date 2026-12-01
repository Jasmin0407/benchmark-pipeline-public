#pragma once
#include <cmath>
#include <optional>
#include <string>
namespace igcl_counter {
struct Input {
    bool energy_supported = false;
    bool time_supported = false;
    bool energy_unit_j = false;
    bool time_unit_s = false;
    std::optional<double> energy;
    std::optional<double> timestamp;
};
struct Result {
    bool valid = false;
    bool progressed = false;
    std::string error_code;
};
class Validator {
public:
    void reset() noexcept { previous_energy_.reset(); previous_time_.reset(); }
    Result validate(const Input& snapshot) noexcept {
        if (!snapshot.energy_supported || !snapshot.time_supported)
            return {false, false, "COUNTER_UNSUPPORTED"};
        if (!snapshot.energy_unit_j || !snapshot.time_unit_s)
            return {false, false, "INVALID_UNIT"};
        if (!snapshot.energy || !snapshot.timestamp ||
            !std::isfinite(*snapshot.energy) || !std::isfinite(*snapshot.timestamp) ||
            *snapshot.energy < 0 || *snapshot.timestamp < 0)
            return {false, false, "INVALID_COUNTER"};
        if (previous_time_ && *snapshot.timestamp <= *previous_time_)
            return {false, false, "SENSOR_TIME_NOT_MONOTONIC"};
        if (previous_energy_ && *snapshot.energy < *previous_energy_)
            return {false, false, "COUNTER_RESET"};
        const bool progressed = !previous_energy_ || *snapshot.energy > *previous_energy_;
        previous_energy_ = *snapshot.energy;
        previous_time_ = *snapshot.timestamp;
        return {true, progressed, {}};
    }
private:
    std::optional<double> previous_energy_;
    std::optional<double> previous_time_;
};
}  // namespace igcl_counter
