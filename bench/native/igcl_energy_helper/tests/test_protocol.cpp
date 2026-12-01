#include "../protocol.hpp"
#include <cassert>
#include <iostream>
using namespace igcl_protocol;
int main() {
    const auto ok = parse_request(R"({"schema_version":1,"request_id":"p-1","command":"READ"})");
    assert(ok.ok && ok.request.request_id == "p-1" && ok.request.command == "READ");
    assert(parse_request(R"({ "command":"HELLO","request_id":"a","schema_version":1 })").ok);
    assert(!parse_request(R"({"schema_version":2,"request_id":"1","command":"HELLO"})").ok);
    assert(!parse_request(R"({"schema_version":1,"request_id":"1","command":"SELECT"})").ok);
    assert(!parse_request(R"({"schema_version":1,"request_id":"1","command":"READ","command":"HELLO"})").ok);
    assert(!parse_request(R"({"schema_version":1,"request_id":"1","command":"READ","foo":"bar"})").ok);
    assert(!parse_request(R"({"schema_version":1,"request_id":"1","command":"READ"} garbage)").ok);
    assert(!parse_request(R"({"schema_version":1,"request_id":"1","command":"READ",})").ok);
    assert(!parse_request(R"({"schema_version":1,"request_id":"1","command":"READ","adapter_id":"a"})").ok);
    assert(parse_request(R"({"schema_version":1,"request_id":"x","command":"SELECT","adapter_id":"luid:00000001:12345678"})").ok);
    assert(json_quote("foo\"bar\\baz") == "\"foo\\\"bar\\\\baz\"");
    assert(success("x", "{}") == R"({"schema_version":1,"request_id":"x","status":"ok","data":{}})");
    assert(failure("x", "INVALID", "bad").find("\"status\":\"error\"") != std::string::npos);
    std::cout << "igcl_protocol: 13 C++ checks passed\n";
}
