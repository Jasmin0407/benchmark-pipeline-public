#include "../counter_validation.hpp"
#include <cassert>
#include <iostream>
#include <limits>
using namespace igcl_counter;
static Input snap(double e, double t) { return {true,true,true,true,e,t}; }
int main() {
    Validator v;
    auto first = v.validate(snap(10.0, 2.0));
    assert(first.valid && first.progressed);
    auto second = v.validate(snap(13.5, 5.5));
    assert(second.valid && second.progressed);
    auto idle = v.validate(snap(13.5, 6.5));
    assert(idle.valid && !idle.progressed); // genuine unchanged counter is NOT fabricated energy
    assert(v.validate(snap(13.6, 6.5)).error_code == "SENSOR_TIME_NOT_MONOTONIC");
    assert(v.validate(snap(13.4, 7.0)).error_code == "COUNTER_RESET");
    assert(v.validate({false,true,true,true,1.0,2.0}).error_code == "COUNTER_UNSUPPORTED");
    assert(v.validate({true,true,false,true,1.0,2.0}).error_code == "INVALID_UNIT");
    assert(v.validate(snap(std::numeric_limits<double>::quiet_NaN(),8.0)).error_code == "INVALID_COUNTER");
    assert(v.validate(snap(-1.0,8.0)).error_code == "INVALID_COUNTER");
    v.reset();
    assert(v.validate(snap(1.0,1.0)).valid);
    std::cout << "igcl_counter: 10 C++ checks passed\n";
}
