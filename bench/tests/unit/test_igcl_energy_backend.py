"""Phase P2: native bridge is faked using a real child process (no IGCL DLL)."""
from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from bench.core.metrics.energy_backend import EnergyBackend, EnergyBackendError
from bench.core.metrics.energy_meter import EnergyMeter
from bench.core.metrics.igcl_energy_backend import IgclEnergyBackend
import bench.core.metrics.igcl_energy_backend as igcl_module

FAKE_HELPER = r'''
import json, sys, time
from pathlib import Path
mode, trace = sys.argv[1:]
with Path(trace).open('a', encoding='utf-8') as file:
    file.write('START\n')
def log(event):
    with Path(trace).open('a', encoding='utf-8') as file:
        file.write(event + '\n')
idx = 0
for raw in sys.stdin:
    req = json.loads(raw)
    command = req['command']
    log(command)
    if mode == 'early_eof' and command == 'HELLO':
        break
    if mode == 'read_eof' and command == 'READ':
        break
    if mode == 'exit_nonzero' and command == 'READ':
        sys.exit(17)
    if mode == 'timeout' and command == 'READ':
        time.sleep(30)
    data = {}
    if command == 'HELLO':
        data = {'telemetry_version': 1, 'api': 'ctlPowerTelemetryGet',
                'bridge_version': '1.0.0', 'igcl_header_version': '1.0',
                'measurement_scope': 'intel_gpu_chip',
                'commands': ['HELLO', 'LIST', 'SELECT', 'READ', 'CLOSE']}
        if mode == 'wrong_hello':
            data['telemetry_version'] = 2
    elif command == 'LIST':
        adapters = [{'adapter_id': 'luid:00000000:00013421', 'vendor_id': '0x8086',
                     'device_id': '0x7D55', 'name': 'Intel(R) Arc(TM) Pro Graphics',
                     'driver_version_raw': '9007199261368988',
                     'identity_strength': 'windows_luid'}]
        if mode == 'multi':
            adapters.append(dict(adapters[0], adapter_id='luid:00000000:00013422'))
        if mode == 'none':
            adapters = []
        if mode == 'wrong_vendor':
            adapters[0]['vendor_id'] = '0x10DE'
        data = {'adapters': adapters}
    elif command == 'SELECT':
        data = {'selected_adapter_id': req['adapter_id'],
                'vendor_id': '0x8086', 'device_id': '0x7D55',
                'measurement_scope': 'intel_gpu_chip'}
        if mode == 'select_wrong':
            data['selected_adapter_id'] = 'not-selected'
    elif command == 'READ':
        idx += 1
        data = {'adapter_id': 'luid:00000000:00013421',
                'vendor_id': '0x8086', 'device_id': '0x7D55',
                'unit': 'J', 'timestamp_unit': 's', 'supported': True,
                'energy_j': [10.0,13.5,17.0][min(idx - 1, 2)],
                'sensor_timestamp_s': [100.0,103.5,107.0][min(idx - 1, 2)],
                'primary_domain': 'intel_gpu_chip', 'process_attribution': False}
        if mode == 'nan':
            data['energy_j'] = float('nan')
        if mode == 'negative':
            data['energy_j'] = -1
        if mode == 'bool_time':
            data['sensor_timestamp_s'] = True
        if mode == 'boolean_energy':
            data['energy_j'] = True
        if mode == 'bad_unit':
            data['unit'] = 'uJ'
        if mode == 'unsupported':
            data['supported'] = False
        if mode == 'wrong_adapter':
            data['adapter_id'] = 'wrong'
        if mode == 'time_flat' and idx == 2:
            data['sensor_timestamp_s'] = 100
        if mode == 'time_back' and idx == 2:
            data['sensor_timestamp_s'] = 99
        if mode == 'energy_back' and idx == 2:
            data['energy_j'] = 9
        if mode == 'bad_json':
            sys.stdout.write('{not json}\n');sys.stdout.flush();continue
        if mode == 'duplicate':
            out = (f'{{"schema_version":1,"request_id":"{req["request_id"]}",'
                   '"status":"ok","data":{},"data":{}}')
            print(out,flush=True);continue
        if mode == 'oversize':
            print('{' + 'a'*70000 + '}',flush=True);continue
    elif command == 'CLOSE':
        data = {'closed': True}
    out = {'schema_version': 1, 'request_id': req['request_id'],
           'status': 'ok', 'data': data}
    if mode == 'bad_schema' and command == 'READ':
        out['schema_version'] = 2
    if mode == 'bad_request_id' and command == 'READ':
        out['request_id'] = 'wrong'
    if mode == 'native_error' and command == 'READ':
        out = {'schema_version': 1, 'request_id': req['request_id'],
               'status': 'error', 'error': {'code':'COUNTER_UNSUPPORTED',
                                          'message':'gpu counter unavailable'}}
    print(json.dumps(out), flush=True)
    if command == 'CLOSE':
        break
'''

@pytest.fixture()
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(igcl_module.platform, "system", lambda: "Windows")
    exe = tmp_path / "igcl_energy_helper.exe"
    exe.write_bytes(b"fake EXE path -- process factory redirects to Python")
    script = tmp_path / "fake_helper.py"
    script.write_text(textwrap.dedent(FAKE_HELPER), encoding="utf-8")
    trace = tmp_path / "trace.txt"
    def make(mode="valid", **kwargs):
        def factory(_command, **popen_kwargs):
            return subprocess.Popen([sys.executable, str(script), mode, str(trace)],
                                    **popen_kwargs)
        return IgclEnergyBackend(helper_path=exe, popen_factory=factory, **kwargs)
    return make, trace, exe


def trace_lines(trace):
    return trace.read_text(encoding="utf-8").splitlines() if trace.exists() else []


def test_lazy_initialization_uses_exact_handshake_and_one_process(fake):
    make, trace, _ = fake
    backend = make()
    assert isinstance(backend, EnergyBackend)
    assert not trace.exists()
    with backend:
        assert backend.available()
        assert backend.available()
        assert trace_lines(trace) == ['START','HELLO','LIST','SELECT']
        assert backend.read_energy() == 10.0
        assert backend.last_sample_time_s() == 100.0
        assert backend.read_energy() == 13.5
        assert backend.last_sample_time_s() == 103.5
        meta = backend.metadata()
        assert meta['primary_domain'] == 'intel_gpu_chip'
        assert meta['telemetry_version'] == 1
        assert meta['adapter_id'] == 'luid:00000000:00013421'
        assert meta['process_attribution'] is False
        assert meta['execution_device_match_validated'] is False
        assert backend.domains()['intel_gpu_chip']['unit'] == 'J'
    assert trace_lines(trace) == ['START','HELLO','LIST','SELECT','READ','READ','CLOSE']
    assert not backend.available()
    with pytest.raises(EnergyBackendError, match='closed'):
        backend.read_energy()


def test_energy_meter_mathematics_without_modifying_meter(fake):
    make, trace, _ = fake
    infer_calls = []
    with make() as backend:
        result = EnergyMeter(backend=backend).measure(
            lambda: infer_calls.append(1), repeats=7, batch_size=2)
        assert result['available'] is True
        assert result['backend'] == 'igcl'
        assert result['total_energy_j'] == pytest.approx(3.5)
        assert result['average_power_w'] == pytest.approx(1.0)
        assert result['duration_source'] == 'backend_counter'
        assert result['duration_s'] == pytest.approx(3.5)
        assert result['energy_per_inference_j'] == pytest.approx(0.5)
        assert result['energy_per_sample_j'] == pytest.approx(0.25)
        assert len(infer_calls) == 7
    assert trace_lines(trace).count('START') == 1
    assert trace_lines(trace).count('READ') == 2


@pytest.mark.parametrize('mode', ['nan','negative','boolean_energy','bool_time','bad_unit','unsupported',
                                  'wrong_adapter','bad_json','duplicate','oversize','native_error',
                                  'bad_schema','bad_request_id'])
def test_invalid_first_read_is_not_a_zero_energy_result(fake, mode):
    make, trace, _ = fake
    with make(mode=mode) as backend:
        assert backend.available()
        with pytest.raises(EnergyBackendError):
            backend.read_energy()
        assert backend.available() is False
        assert backend.last_sample_time_s() is None
        assert backend.unavailable_reason()
    assert 'READ' in trace_lines(trace)


@pytest.mark.parametrize('mode', ['time_flat','time_back','energy_back'])
def test_invalid_second_read_is_not_accepted(fake, mode):
    make, _, _ = fake
    with make(mode=mode) as backend:
        assert backend.available()
        assert backend.read_energy() == 10
        assert backend.last_sample_time_s() == 100
        with pytest.raises(EnergyBackendError):
            backend.read_energy()
        assert backend.last_sample_time_s() is None


@pytest.mark.parametrize('mode', ['wrong_hello','none','wrong_vendor','select_wrong','multi','early_eof'])
def test_handshake_or_adapter_failure_is_unavailable_not_fallback(fake, mode):
    make, trace, _ = fake
    with make(mode=mode) as backend:
        assert backend.available() is False
        assert backend.unavailable_reason()
    assert trace_lines(trace).count('START') == 1


def test_explicit_adapter_id_avoids_ambiguity(fake):
    make, _, _ = fake
    with make(mode='multi', adapter_id='luid:00000000:00013421') as backend:
        assert backend.available()


@pytest.mark.parametrize('mode', ['read_eof', 'exit_nonzero'])
def test_eof_during_read_marks_unavailable_and_cleans_up(fake, mode):
    make, _, _ = fake
    with make(mode=mode) as backend:
        assert backend.available()
        with pytest.raises(EnergyBackendError, match='(closed stdout|terminated)'):
            backend.read_energy()
        assert not backend.available()


def test_timeout_is_bounded_and_fails_closed(fake):
    make, trace, _ = fake
    with make(mode='timeout', timeout_s=1.0) as backend:
        assert backend.available()
        with pytest.raises(EnergyBackendError, match='timeout'):
            backend.read_energy()
        assert not backend.available()
    assert trace_lines(trace).count('READ') == 1


def test_missing_helper_or_unsupported_platform_fails_without_child(fake, monkeypatch):
    make, trace, exe = fake
    exe.unlink()
    assert not make().available()
    assert not trace.exists()
    monkeypatch.setattr(igcl_module.platform, 'system', lambda: 'Linux')
    assert not make().available()
    assert not trace.exists()


def test_invalid_constructor_arguments(fake):
    make, _, _ = fake
    for bad in ('', '0xZZZZ', '1234'):
        with pytest.raises(ValueError):
            make(device_id=bad)
    with pytest.raises(ValueError):
        make(timeout_s=0)
    with pytest.raises(ValueError):
        make(adapter_id='')


def test_energy_meter_reports_unavailable_when_native_counter_fails(fake):
    make, _, _ = fake
    with make(mode='native_error') as backend:
        result = EnergyMeter(backend=backend).measure(lambda: None, repeats=10)
        assert result['available'] is False
        assert 'COUNTER_UNSUPPORTED' in result['reason']
        assert 'total_energy_j' not in result


def test_module_import_requires_no_igcl_dll():
    assert IgclEnergyBackend.name == 'igcl'
