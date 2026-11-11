"""One-command Phase 4-8 protocol for Windows (read-only toward existing runs).

The protocol runs pre-flight tests, 3 isolated sampler workloads, paired CPU
energy on/off controls, balanced multi-device repetitions, and a JSON report.
All generated configurations and output directories are unique per protocol run.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import uuid

import yaml

from bench.core.metrics.cpu_meter import CpuMeter
from bench.core.metrics.memory_meter import MemoryMeter
from bench.core.measure.measurement_diagnostics import analyze_sampler
from bench.tools.validate_scientific_protocol import collect_run, describe_repeats


def _hash(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()


def _git(*args:str)->str|None:
    try:
        r=subprocess.run(["git",*args],capture_output=True,text=True,timeout=15,check=True)
        return r.stdout.strip()
    except (OSError,subprocess.SubprocessError):return None


def _versions()->dict[str,str|None]:
    out={}
    for n in ("pytest","openvino","onnxruntime","torch","psutil","numpy","PyYAML"):
        try:out[n]=importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:out[n]=None
    return out


def _cpu_workload(kind:str):
    if kind=="idle":time.sleep(0.006)
    elif kind=="cpu":
        end=time.perf_counter()+0.006
        x=1.0
        while time.perf_counter()<end:x=x*1.0000001+0.0000003
    else:raise ValueError(kind)


def isolated_sampler(workload:str,seconds:float=3.0,hz:int=75)->dict:
    cpu=CpuMeter(sample_hz=hz)
    mem=MemoryMeter(sample_hz=hz)
    diag={}
    cpu.start(diagnostics_enabled=True)
    try:
        mem_result=mem.measure(fn=lambda:_cpu_workload(workload),repeats=1,
                               pre_roll_s=0.0,post_delay_s=0.0,mode="dynamic",
                               dynamic_infer_s=seconds, diagnostics=diag)
    finally:cpu.stop()
    s=diag.get("inference_start");e=diag.get("inference_end")
    cr=cpu.snapshot_diagnostics()
    result={"workload":workload,"duration_target_s":seconds,
            "actual_duration_s":mem_result.get("inference_duration_s"),
            "cpu":analyze_sampler(sample_times_ns=cr["sample_times_ns"],
                    sample_values=cr["cpu_pct"],interval_s=cr["intervals_s"],
                    window_start_ns=s,window_end_ns=e,target_hz=hz),
            "rss":analyze_sampler(sample_times_ns=diag.get("sample_times_ns") or [],
                    sample_values=diag.get("rss_bytes") or [],
                    window_start_ns=s,window_end_ns=e,target_hz=hz)}
    return result


def _run_process(cmd:list[str],log:Path)->dict:
    log.parent.mkdir(parents=True,exist_ok=True)
    t=time.perf_counter()
    with log.open("w",encoding="utf-8",errors="replace") as f:
        f.write("CMD: " + " ".join(cmd)+"\n\n");f.flush()
        p=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=False)
    return {"returncode":p.returncode,"duration_s":round(time.perf_counter()-t,3),"log":str(log)}


def _save_json(path:Path,contents:dict)->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(contents,ensure_ascii=False,indent=2,default=str),encoding="utf-8")


def _run_config(cfg:dict,condition:str,order:list[str],energy:bool,folder:Path)->tuple[Path,Path]:
    # Never mutate the original supplied YAML; every experiment has a unique run_name.
    new=deepcopy(cfg)
    new["devices_to_test"]=order
    new.setdefault("metrics",{}).setdefault("energy",{})["enabled"]=energy
    new["diagnostics"]={"enabled":True}
    new.setdefault("output",{})["base_dir"]=str(folder/"benchmarks")
    name=f"{condition}_{uuid.uuid4().hex[:8]}"
    new["output"]["run_name"]=name
    target=folder/"configs"/(name+".yaml")
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(yaml.safe_dump(new,sort_keys=False,allow_unicode=True),encoding="utf-8")
    return target,folder/"benchmarks"/name


def _find_single_run(parent:Path)->Path|None:
    directories=sorted((p for p in parent.iterdir() if p.is_dir()),key=lambda p:p.stat().st_mtime) if parent.exists() else []
    return directories[-1] if len(directories)==1 else None


def main()->int:
    a=argparse.ArgumentParser(description="Single-command controlled scientific validation")
    a.add_argument("--config",type=Path,required=True)
    a.add_argument("--mode",choices=["quick","full"],default="full")
    a.add_argument("--out",type=Path,default=Path("runs/scientific_protocol"))
    a.add_argument("--skip-tests",action="store_true")
    opt=a.parse_args()
    cfg=yaml.safe_load(opt.config.read_text(encoding="utf-8"))
    if not isinstance(cfg,dict) or not cfg.get("model",{}).get("path"):
        a.error("Config model.path is missing")
    model=Path(cfg["model"]["path"])
    if not model.is_file():a.error(f"Model file not found: {model} (fix model.path in YAML first)")
    if not cfg.get("model",{}).get("backend") in ("openvino","ov"):
        a.error("Only OpenVINO multi-device config is supported by this protocol")
    ident=datetime.now().strftime("%Y-%m-%d_%H-%M-%S")+"_"+uuid.uuid4().hex[:6]
    folder=opt.out/ident
    folder.mkdir(parents=True,exist_ok=False)
    state={"mode":opt.mode,"protocol_id":ident,"python":sys.version,"system":platform.platform(),
           "repository_commit":_git("rev-parse","HEAD"),"git_status_before":_git("status","--short"),
           "model_path":str(model.resolve()),"model_sha256":_hash(model),
           "config_sha256":_hash(opt.config),"package_versions":_versions(),
           "test_runs":[],"isolated_sampling":[],"benchmark_runs":[],"status":"in_progress"}
    statefile=folder/"protocol_result.json";_save_json(statefile,state)
    if not opt.skip_tests:
        for label,targets in (("unit",["bench/tests/unit"]),("integration",["bench/tests/integration"])):
            result=_run_process([sys.executable,"-m","pytest",*targets,"-q"],folder/"logs"/(label+".log"))
            state["test_runs"].append({"suite":label,**result});_save_json(statefile,state)
            if result["returncode"]!=0:
                state["status"]="tests_failed_no_hardware_runs";_save_json(statefile,state)
                print(f"ERROR: {label} failed. Review {result['log']}");return 2
    reps=3 if opt.mode=="full" else 1
    for mode in ("idle","cpu"):
        for _ in range(reps):
            state["isolated_sampling"].append(isolated_sampler(mode))
            _save_json(statefile,state)
    cpu_pairs=5 if opt.mode=="full" else 1
    for i in range(cpu_pairs):
        # Alternating measurement order controls for time/thermal drift.
        for energy in ([True,False] if i%2==0 else [False,True]):
            condition=f"cpu_pair_{i+1:02d}_"+("energy_on" if energy else "energy_off")
            configpath,run_parent=_run_config(cfg,condition,["CPU"],energy,folder)
            result=_run_process([sys.executable,"-m","bench.cli.multi",str(configpath),"--plot","--report"],
                                folder/"logs"/(condition+".log"))
            run_dir=_find_single_run(run_parent)
            row={"condition":"cpu_energy_on" if energy else "cpu_energy_off",
                 "order":["CPU"],"config":str(configpath),**result,
                 "analysis":collect_run(run_dir,["cpu"]) if run_dir else {"status":"fail","failures":["no_single_run_directory"]}}
            state["benchmark_runs"].append(row);_save_json(statefile,state)
            if result["returncode"]!=0 or row["analysis"]["status"]=="fail":
                state["status"]="benchmark_failed";_save_json(statefile,state)
                print("ERROR in",condition,"see",result["log"]);return 3
    orders=[["CPU","GPU","NPU"],["GPU","NPU","CPU"],["NPU","CPU","GPU"]]
    num_multi=3 if opt.mode=="full" else 1
    for i in range(num_multi):
        condition=f"multi_{i+1:02d}"
        order=orders[i]
        configpath,run_parent=_run_config(cfg,condition,order,True,folder)
        result=_run_process([sys.executable,"-m","bench.cli.multi",str(configpath),"--plot","--report"],
                            folder/"logs"/(condition+".log"))
        run_dir=_find_single_run(run_parent)
        row={"condition":"multi","order":order,"config":str(configpath),**result,
             "analysis":collect_run(run_dir,[x.lower() for x in order]) if run_dir else {"status":"fail","failures":["no_single_run_directory"]}}
        state["benchmark_runs"].append(row);_save_json(statefile,state)
        if result["returncode"]!=0 or row["analysis"]["status"]=="fail":
            state["status"]="benchmark_failed";_save_json(statefile,state)
            print("ERROR in",condition,"see",result["log"]);return 3
    state["repeat_statistics"]=describe_repeats(state["benchmark_runs"])
    state["status"]="completed_with_sampling_warnings" if any(
        d["analysis"]["status"]=="warning" for d in state["benchmark_runs"]) else "completed"
    _save_json(statefile,state)
    # concise completion report, preserving detailed machine-readable evidence
    md=["# Phase 4-8 scientific validation report", "",f"Protocol: `{ident}`", "",
        f"Result: **{state['status']}**", "",f"Model SHA-256: `{state['model_sha256']}`", "",
        "Tests and detailed per-device gate results are in `protocol_result.json`.","",
        "## Independent run statistics", "",
        "| Condition/device | n runs | Median mean latency (ms) | SD (ms) |", "|---|---:|---:|---:|"]
    for key,v in sorted(state["repeat_statistics"].items()):
        sd="n/a" if v["sd_across_runs_ms"] is None else f"{v['sd_across_runs_ms']:.4f}"
        md.append(f"| {key} | {v['n_independent_runs']} | {v['median_mean_latency_ms']:.4f} | {sd} |")
    md += ["","## Limitations", "",
           "CPU sampling coverage is observational and capped; not a guarantee that every instant was sampled.",
           "CPU process-time audit spans full resource window; compare it separately from inference-only samples.",
           "Energy counter RAPL_Package0_PKG is CPU-package energy, NOT isolated GPU/NPU energy.",
           "Energy-call timings are instrumented; compare energy-on/off as independent runs and check thermal/power context.",
           "Even clean tests do not prove clinical accuracy, hardware generalization, or universal scientific repeatability."]
    (folder/"REPORT.md").write_text("\n".join(md)+"\n",encoding="utf-8")
    print("Protocol:",state["status"],"\nOutput:",folder)
    return 0

if __name__=="__main__":raise SystemExit(main())
