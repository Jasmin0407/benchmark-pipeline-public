#pragma once
// IGCL energy helper: deliberately narrow JSONL v1 protocol.
// No third-party dependencies; accepts only a FLAT JSON object with ASCII
// string values and a numeric schema_version. Rejects unknown/duplicate keys.
// It is NOT intended to be a general-purpose JSON parser.
#include <cctype>
#include <cstdint>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace igcl_protocol {
constexpr int kSchemaVersion = 1;
constexpr size_t kMaxRequestBytes = 8192;
constexpr size_t kMaxIdLength = 64;

struct Request {
    std::string request_id;
    std::string command;
    std::string adapter_id;
    std::string device_id;
};
struct ParseResult {
    bool ok = false;
    Request request;
    std::string error_code;
    std::string error_message;
};

inline std::string json_quote(const std::string& value) {
    std::ostringstream out;
    out << '"';
    const char* hex = "0123456789abcdef";
    for (unsigned char c : value) {
        switch (c) {
            case '"': out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\b': out << "\\b"; break;
            case '\f': out << "\\f"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (c < 0x20) out << "\\u00" << hex[c >> 4] << hex[c & 15];
                else out << static_cast<char>(c);
        }
    }
    return out.str() + '"';
}
inline std::string success(const std::string& request_id, const std::string& data_json) {
    return "{\"schema_version\":1,\"request_id\":" + json_quote(request_id) +
           ",\"status\":\"ok\",\"data\":" + data_json + "}";
}
inline std::string failure(const std::string& request_id,
                           const std::string& code, const std::string& message) {
    return "{\"schema_version\":1,\"request_id\":" + json_quote(request_id) +
           ",\"status\":\"error\",\"error\":{\"code\":" + json_quote(code) +
           ",\"message\":" + json_quote(message) + "}}";
}

class Reader {
public:
    explicit Reader(const std::string& source) : source_(source) {}
    void ws() {
        while (offset_ < source_.size() && (source_[offset_] == ' ' ||
               source_[offset_] == '\t' || source_[offset_] == '\r')) ++offset_;
    }
    bool token(char ch) {
        ws();
        if (offset_ < source_.size() && source_[offset_] == ch) { ++offset_; return true; }
        return false;
    }
    bool end() { ws(); return offset_ == source_.size(); }
    bool quoted(std::string& result) {
        ws();
        if (offset_ >= source_.size() || source_[offset_++] != '"') return false;
        result.clear();
        while (offset_ < source_.size()) {
            const unsigned char c = static_cast<unsigned char>(source_[offset_++]);
            if (c == '"') return true;
            if (c < 0x20 || c > 0x7e) return false; // explicit ASCII-only request protocol
            if (c != '\\') { result.push_back(static_cast<char>(c)); continue; }
            if (offset_ >= source_.size()) return false;
            const char esc = source_[offset_++];
            switch (esc) {
                case '"': result += '"'; break;
                case '\\': result += '\\'; break;
                case '/': result += '/'; break;
                case 'b': result += '\b'; break;
                case 'f': result += '\f'; break;
                case 'n': result += '\n'; break;
                case 'r': result += '\r'; break;
                case 't': result += '\t'; break;
                case 'u': {
                    if (offset_ + 4 > source_.size()) return false;
                    int cp = 0;
                    for (int i = 0; i < 4; ++i) {
                        const char h = source_[offset_++];
                        const int v = h >= '0' && h <= '9' ? h - '0' :
                            h >= 'a' && h <= 'f' ? h - 'a' + 10 :
                            h >= 'A' && h <= 'F' ? h - 'A' + 10 : -1;
                        if (v < 0) return false;
                        cp = (cp << 4) | v;
                    }
                    if (cp > 127 || cp < 32) return false;
                    result += static_cast<char>(cp);
                    break;
                }
                default: return false;
            }
        }
        return false;
    }
    bool integer(int& result) {
        ws();
        if (offset_ >= source_.size() || !std::isdigit(static_cast<unsigned char>(source_[offset_]))) return false;
        if (source_[offset_] == '0') {
            ++offset_;
            if (offset_ < source_.size() && std::isdigit(static_cast<unsigned char>(source_[offset_]))) return false;
            result = 0; return true;
        }
        int value = 0;
        while (offset_ < source_.size() && std::isdigit(static_cast<unsigned char>(source_[offset_]))) {
            const int digit = source_[offset_++] - '0';
            if (value > 1000000) return false;
            value = value * 10 + digit;
        }
        result = value;
        return true;
    }
private:
    const std::string& source_;
    size_t offset_ = 0;
};

inline bool safe_id(const std::string& s) {
    if (s.empty() || s.size() > kMaxIdLength) return false;
    for (unsigned char c : s) {
        if (!std::isalnum(c) && c != '_' && c != '-' && c != '.' && c != ':') return false;
    }
    return true;
}
inline ParseResult parse_request(const std::string& line) {
    ParseResult result;
    result.error_code = "BAD_REQUEST";
    result.error_message = "Invalid JSONL request; expected flat v1 object";
    if (line.size() > kMaxRequestBytes) {
        result.error_code = "REQUEST_TOO_LARGE";
        return result;
    }
    Reader parser(line);
    if (!parser.token('{')) return result;
    std::map<std::string, std::string> attrs;
    int version = -1;
    if (!parser.token('}')) {
        do {
            std::string key, value;
            if (!parser.quoted(key) || !parser.token(':')) return result;
            if (attrs.count(key) || (key == "schema_version" && version != -1)) {
                result.error_code = "DUPLICATE_FIELD";
                return result;
            }
            if (key == "schema_version") {
                if (!parser.integer(version)) return result;
            } else if (key == "request_id" || key == "command" ||
                       key == "adapter_id" || key == "device_id") {
                if (!parser.quoted(value)) return result;
                attrs.emplace(key, std::move(value));
            } else {
                result.error_code = "UNKNOWN_FIELD";
                result.error_message = "Unexpected request key: " + key;
                return result;
            }
            if (parser.token('}')) break;
            if (!parser.token(',')) return result;
        } while (true);
    }
    if (!parser.end()) return result;
    if (version != kSchemaVersion) {
        result.error_code = "SCHEMA_VERSION_UNSUPPORTED";
        result.error_message = "Required schema_version: 1";
        return result;
    }
    result.request.request_id = attrs["request_id"];
    if (!safe_id(result.request.request_id)) {
        result.error_code = "INVALID_REQUEST_ID";
        result.error_message = "request_id must contain 1..64 ASCII letters/digits/_.:-";
        return result;
    }
    result.request.command = attrs["command"];
    const bool has_adapter = attrs.find("adapter_id") != attrs.end();
    const bool has_device = attrs.find("device_id") != attrs.end();
    if (has_adapter) result.request.adapter_id = attrs.at("adapter_id");
    if (has_device) result.request.device_id = attrs.at("device_id");
    if (result.request.command != "HELLO" && result.request.command != "LIST" &&
        result.request.command != "SELECT" && result.request.command != "READ" &&
        result.request.command != "CLOSE") {
        result.error_code = "UNKNOWN_COMMAND";
        result.error_message = "Allowed commands: HELLO, LIST, SELECT, READ, CLOSE";
        return result;
    }
    if (result.request.command == "SELECT") {
        if (result.request.adapter_id.empty()) {
            result.error_code = "ADAPTER_ID_REQUIRED";
            result.error_message = "SELECT requires an exact adapter_id from LIST";
            return result;
        }
    } else if (has_adapter || has_device) {
        result.error_code = "UNEXPECTED_ARGUMENT";
        result.error_message = "Only SELECT accepts adapter_id/device_id";
        return result;
    }
    result.ok = true;
    result.error_code.clear();
    result.error_message.clear();
    return result;
}
} // namespace igcl_protocol
