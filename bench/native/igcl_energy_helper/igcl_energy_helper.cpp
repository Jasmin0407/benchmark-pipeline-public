// IGCL telemetry V1 read-only JSONL helper for the separate benchmark energy pass.
// No power limits, frequency settings, or alternative energy APIs are used.
// ABI: use exactly the official IGCL header + Intel's cApiWrapper.cpp.
#define NOMINMAX
#include <windows.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "protocol.hpp"
#include "counter_validation.hpp"
#define CTL_APIEXPORT
#include "igcl_api.h"

namespace {
namespace wire = igcl_protocol;
using Clock = std::chrono::steady_clock;
constexpr DWORD kDefaultIdleTimeoutMs = 120000;

std::string hex32(uint32_t value, int width = 4) {
    std::ostringstream out;
    out << "0x" << std::hex << std::uppercase << std::setw(width) << std::setfill('0') << value;
    return out.str();
}
std::string hex_luid(const LUID& luid) {
    std::ostringstream out;
    out << "luid:" << std::hex << std::uppercase << std::setfill('0')
        << std::setw(8) << static_cast<uint32_t>(luid.HighPart) << ":"
        << std::setw(8) << static_cast<uint32_t>(luid.LowPart);
    return out.str();
}
std::string number(double value) {
    if (!std::isfinite(value)) throw std::runtime_error("Non-finite telemetry value");
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17) << value;
    return out.str();
}
std::optional<double> to_double(const ctl_oc_telemetry_item_t& v) {
    if (!v.bSupported) return std::nullopt;
    switch (v.type) {
        case CTL_DATA_TYPE_INT8: return static_cast<double>(v.value.data8);
        case CTL_DATA_TYPE_UINT8: return static_cast<double>(v.value.datau8);
        case CTL_DATA_TYPE_INT16: return static_cast<double>(v.value.data16);
        case CTL_DATA_TYPE_UINT16: return static_cast<double>(v.value.datau16);
        case CTL_DATA_TYPE_INT32: return static_cast<double>(v.value.data32);
        case CTL_DATA_TYPE_UINT32: return static_cast<double>(v.value.datau32);
        case CTL_DATA_TYPE_INT64: return static_cast<double>(v.value.data64);
        case CTL_DATA_TYPE_UINT64: return static_cast<double>(v.value.datau64);
        case CTL_DATA_TYPE_FLOAT: return static_cast<double>(v.value.datafloat);
        case CTL_DATA_TYPE_DOUBLE: return v.value.datadouble;
        default: return std::nullopt;
    }
}
struct Adapter {
    ctl_device_adapter_handle_t handle = nullptr;
    std::string adapter_id;
    std::string name;
    std::string vendor_id;
    std::string device_id;
    uint64_t driver_version = 0;
    bool has_luid = false;
};
struct BridgeError : std::runtime_error {
    std::string code;
    BridgeError(std::string c, std::string detail)
        : std::runtime_error(std::move(detail)), code(std::move(c)) {}
};
class Runtime {
public:
    ~Runtime() { close(); }
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;
    Runtime() = default;

    std::string hello() const {
        return "{\"bridge_version\":\"1.0.0\",\"api\":\"ctlPowerTelemetryGet\"," 
               "\"telemetry_version\":1,\"igcl_header_version\":" +
               wire::json_quote(std::to_string(CTL_IMPL_MAJOR_VERSION) + "." +
                                std::to_string(CTL_IMPL_MINOR_VERSION)) +
               ",\"measurement_scope\":\"intel_gpu_chip\"," 
               "\"commands\":[\"HELLO\",\"LIST\",\"SELECT\",\"READ\",\"CLOSE\"],"
               "\"max_request_bytes\":8192,\"minimum_read_interval_ms\":50} ";
    }
    std::string list() {
        try { ensure_initialized(); }
        catch (...) { close(); throw; }
        std::string json = "{\"adapters\":[";
        for (size_t i = 0; i < adapters_.size(); ++i) {
            const auto& a = adapters_[i];
            if (i) json += ',';
            json += "{\"adapter_id\":" + wire::json_quote(a.adapter_id) +
                ",\"vendor_id\":" + wire::json_quote(a.vendor_id) +
                ",\"device_id\":" + wire::json_quote(a.device_id) +
                ",\"name\":" + wire::json_quote(a.name) +
                ",\"driver_version_raw\":" + wire::json_quote(std::to_string(a.driver_version)) +
                ",\"identity_strength\":" + wire::json_quote(a.has_luid ? "windows_luid" : "unique_pci_only") +
                ",\"has_luid\":" + std::string(a.has_luid ? "true" : "false") + "}";
        }
        return json + "]}";
    }
    std::string select(const std::string& adapter_id, const std::string& device_id) {
        try { ensure_initialized(); }
        catch (...) { close(); throw; }
        const Adapter* found = nullptr;
        for (auto& a : adapters_) {
            if (a.adapter_id != adapter_id) continue;
            if (!device_id.empty() && a.device_id != device_id) continue;
            if (found) throw BridgeError("AMBIGUOUS_ADAPTER", "Multiple adapters match the requested identity");
            found = &a;
        }
        if (!found) throw BridgeError("ADAPTER_NOT_FOUND", "Requested adapter_id/device_id is unavailable");
        if (found->vendor_id != "0x8086") {
            throw BridgeError("ADAPTER_IDENTITY_UNVERIFIED", "Only an explicitly selected Intel GPU is allowed");
        }
        selected_ = found;
        validator_.reset();
        return "{\"selected_adapter_id\":" + wire::json_quote(selected_->adapter_id) +
            ",\"vendor_id\":" + wire::json_quote(selected_->vendor_id) +
            ",\"device_id\":" + wire::json_quote(selected_->device_id) +
            ",\"identity_strength\":" + wire::json_quote(selected_->has_luid ? "windows_luid" : "unique_pci_only") +
            ",\"measurement_scope\":\"intel_gpu_chip\"}";
    }
    std::string read() {
        if (!selected_) throw BridgeError("SELECT_REQUIRED", "SELECT an Intel adapter before READ");
        ctl_power_telemetry_t telemetry{};
        telemetry.Size = sizeof(telemetry);
        telemetry.Version = 1;
        const auto rc = ctlPowerTelemetryGet(selected_->handle, &telemetry);
        if (rc != CTL_RESULT_SUCCESS) {
            throw BridgeError("IGCL_TELEMETRY_ERROR", "ctlPowerTelemetryGet returned " + hex32(static_cast<uint32_t>(rc), 8));
        }
        const auto& energy = telemetry.gpuEnergyCounter;
        const auto& timestamp = telemetry.timeStamp;
        const auto e = to_double(energy), t = to_double(timestamp);
        const igcl_counter::Input snapshot{
            energy.bSupported != 0, timestamp.bSupported != 0,
            energy.units == CTL_UNITS_ENERGY_JOULES,
            timestamp.units == CTL_UNITS_TIME_SECONDS,
            e, t
        };
        const auto verdict = validator_.validate(snapshot);
        if (!verdict.valid)
            throw BridgeError(verdict.error_code, "Telemetry V1 snapshot rejected: " + verdict.error_code);
        const bool progressed = verdict.progressed;
        return "{\"adapter_id\":" + wire::json_quote(selected_->adapter_id) +
               ",\"vendor_id\":" + wire::json_quote(selected_->vendor_id) +
               ",\"device_id\":" + wire::json_quote(selected_->device_id) +
               ",\"energy_j\":" + number(*e) +
               ",\"sensor_timestamp_s\":" + number(*t) +
               ",\"unit\":\"J\",\"timestamp_unit\":\"s\"," 
               "\"supported\":true,\"counter_progress\":" +
               std::string(progressed ? "true" : "false") +
               ",\"primary_domain\":\"intel_gpu_chip\",\"process_attribution\":false}";
    }
    void close() noexcept {
        selected_ = nullptr;
        adapters_.clear();
        if (api_) { ctlClose(api_); api_ = nullptr; }
        initialized_ = false;
    }
private:
    void ensure_initialized() {
        if (initialized_) return;
        ctl_init_args_t args{};
        args.Size = sizeof(args);
        args.Version = 0;
        args.AppVersion = CTL_MAKE_VERSION(CTL_IMPL_MAJOR_VERSION, CTL_IMPL_MINOR_VERSION);
        args.flags = CTL_INIT_FLAG_USE_LEVEL_ZERO; // proven V1 path in IGCL diagnostic v2
        auto rc = ctlInit(&args, &api_);
        if (rc != CTL_RESULT_SUCCESS || api_ == nullptr) {
            if (api_) { ctlClose(api_); api_ = nullptr; }
            throw BridgeError("IGCL_INIT_FAILED", "ctlInit returned " + hex32(static_cast<uint32_t>(rc), 8));
        }
        // Enumeration must finish before initialization is considered successful.
        uint32_t count = 0;
        rc = ctlEnumerateDevices(api_, &count, nullptr);
        if (rc != CTL_RESULT_SUCCESS || count > 128)
            throw BridgeError("ENUMERATION_FAILED", "ctlEnumerateDevices count failed or count > 128");
        std::vector<ctl_device_adapter_handle_t> handles(count, nullptr);
        if (count != 0) {
            rc = ctlEnumerateDevices(api_, &count, handles.data());
            if (rc != CTL_RESULT_SUCCESS || count > handles.size())
                throw BridgeError("ENUMERATION_FAILED", "ctlEnumerateDevices list failed");
        }
        for (uint32_t i = 0; i < count; ++i) {
            if (!handles[i]) continue;
            ctl_device_adapter_properties_t properties{};
            LUID luid{};
            properties.Size = sizeof(properties);
            properties.Version = 2;
            properties.pDeviceID = &luid;
            properties.device_id_size = sizeof(luid);
            rc = ctlGetDeviceProperties(handles[i], &properties);
            if (rc != CTL_RESULT_SUCCESS) {
                // Device without validated identity is intentionally not selectable.
                std::cerr << "IGCL adapter properties unavailable: " << hex32(static_cast<uint32_t>(rc), 8) << '\n';
                continue;
            }
            Adapter a{};
            a.handle = handles[i];
            a.name = properties.name;
            a.vendor_id = hex32(properties.pci_vendor_id);
            a.device_id = hex32(properties.pci_device_id);
            a.driver_version = properties.driver_version;
            a.has_luid = (luid.HighPart != 0 || luid.LowPart != 0);
            // A missing LUID is not converted into an unstable adapter index.
            // A PCI identity may be selected only if UNIQUE in this LIST;
            // SELECT explicitly rejects duplicates. P3 must still prove
            // correspondence to the OpenVINO execution device.
            a.adapter_id = a.has_luid ? hex_luid(luid) :
                "pci:" + a.vendor_id.substr(2) + ":" + a.device_id.substr(2);
            adapters_.push_back(std::move(a));
        }
        initialized_ = true;
    }
    ctl_api_handle_t api_ = nullptr;
    bool initialized_ = false;
    std::vector<Adapter> adapters_;
    const Adapter* selected_ = nullptr;
    igcl_counter::Validator validator_;
};

// The actual production transport is a byte-mode stdin pipe managed by P2 via
// subprocess.Popen. PeekNamedPipe lets us enforce an idle deadline and cap a
// request before allocating memory proportional to hostile input.
enum class LineStatus { Ok, Eof, Timeout, Oversized, IOError };
struct LineResult { LineStatus status; std::string line; };
LineResult read_pipe_line(HANDLE in, DWORD timeout_ms) {
    std::string line;
    line.reserve(256);
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    bool oversized = false;
    while (true) {
        DWORD available = 0;
        if (!PeekNamedPipe(in, nullptr, 0, nullptr, &available, nullptr)) {
            const auto error = GetLastError();
            if (error == ERROR_BROKEN_PIPE) {
                return {line.empty() ? LineStatus::Eof : LineStatus::IOError, {}};
            }
            return {LineStatus::IOError, {}};
        }
        if (available == 0) {
            if (Clock::now() >= deadline) return {LineStatus::Timeout, {}};
            Sleep(5);
            continue;
        }
        char ch = 0;
        DWORD n = 0;
        if (!ReadFile(in, &ch, 1, &n, nullptr) || n == 0) return {LineStatus::IOError, {}};
        if (ch == '\n') {
            if (oversized) return {LineStatus::Oversized, {}};
            return {LineStatus::Ok, line};
        }
        if (!oversized) {
            if (line.size() < wire::kMaxRequestBytes) line += ch;
            else oversized = true;
        }
    }
}
LineResult read_line(HANDLE in, DWORD timeout_ms) {
    if (GetFileType(in) == FILE_TYPE_PIPE) return read_pipe_line(in, timeout_ms);
    // File/console input is provided only for manual smoke tests. The P2
    // pipeline must use pipes, with its own per-request response timeout.
    std::string line;
    if (!std::getline(std::cin, line)) return {LineStatus::Eof, {}};
    if (line.size() > wire::kMaxRequestBytes) return {LineStatus::Oversized, {}};
    return {LineStatus::Ok, line};
}
} // namespace

int main(int argc, char** argv) {
    DWORD idle_timeout_ms = kDefaultIdleTimeoutMs;
    if (argc == 3 && std::string(argv[1]) == "--idle-timeout-ms") {
        try {
            const auto n = std::stoull(argv[2]);
            if (n < 1000 || n > 3600000) throw std::out_of_range("idle timeout out of range");
            idle_timeout_ms = static_cast<DWORD>(n);
        } catch (...) { std::cerr << "Expected --idle-timeout-ms 1000..3600000\n"; return 2; }
    } else if (argc != 1) {
        std::cerr << "Usage: igcl_energy_helper [--idle-timeout-ms 120000]\n";
        return 2;
    }
    Runtime runtime;
    const HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
    if (!in || in == INVALID_HANDLE_VALUE) return 3;
    while (true) {
        const auto line = read_line(in, idle_timeout_ms);
        if (line.status == LineStatus::Eof) return 0;
        if (line.status == LineStatus::IOError) return 3;
        if (line.status == LineStatus::Timeout) {
            std::cerr << "IGCL helper idle timeout; closing\n";
            return 4;
        }
        if (line.status == LineStatus::Oversized) {
            std::cout << wire::failure("", "REQUEST_TOO_LARGE", "JSONL line exceeds 8192 bytes") << std::endl;
            continue;
        }
        const auto request = wire::parse_request(line.line);
        if (!request.ok) {
            std::cout << wire::failure(request.request.request_id, request.error_code,
                                       request.error_message) << std::endl;
            continue;
        }
        bool closing = false;
        try {
            std::string result;
            if (request.request.command == "HELLO") result = runtime.hello();
            else if (request.request.command == "LIST") result = runtime.list();
            else if (request.request.command == "SELECT")
                result = runtime.select(request.request.adapter_id, request.request.device_id);
            else if (request.request.command == "READ") result = runtime.read();
            else if (request.request.command == "CLOSE") {
                runtime.close();
                result = "{\"closed\":true}";
                closing = true;
            }
            std::cout << wire::success(request.request.request_id, result) << std::endl;
        } catch (const BridgeError& error) {
            std::cout << wire::failure(request.request.request_id, error.code, error.what()) << std::endl;
        } catch (const std::exception& error) {
            std::cout << wire::failure(request.request.request_id, "INTERNAL_ERROR", error.what()) << std::endl;
        } catch (...) {
            std::cout << wire::failure(request.request.request_id, "INTERNAL_ERROR", "Unknown native exception") << std::endl;
        }
        if (closing) return 0;
    }
}
