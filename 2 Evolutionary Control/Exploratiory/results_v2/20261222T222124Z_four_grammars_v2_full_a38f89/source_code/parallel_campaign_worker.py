"""Execute one original V2 search campaign with the common initial library."""
import os
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY","true")
import argparse, copy, json
from pathlib import Path
import numpy as np
from physics import build_physics,evaluate_protocol
from orchestration import physical_program_key
from reporting import RunJournal,save_json,read_jsonl
from search import run_campaign
p=argparse.ArgumentParser()
p.add_argument("serial_prefix");p.add_argument("output");p.add_argument("family");p.add_argument("method")
args=p.parse_args()
serial=Path(args.serial_prefix); out=Path(args.output)
cfg=json.loads((serial/"config.json").read_text())
prior=read_jsonl(serial/"evaluations.jsonl")
initial=[r for r in prior if r["method"]=="initial"]
assert len(initial)==24
journal=RunJournal(out,cfg)
context=build_physics(cfg)
save_json(out/"calibration.json",context.calibration)
# Check that fresh calibration is identical to the shared initial calibration.
reference=json.loads((serial/"calibration.json").read_text())
for k in ("initial_concentration_mol_m3","target_concentration_mol_m3","initial_ocv_V","target_ocv_V"):
    assert np.isclose(context.calibration[k],reference[k],rtol=1e-10,atol=1e-10)
completed=[r for r in prior if r["method"]=="initial" or (r["grammar"]=="hold" and r["method"]=="Random")]
# Partial hold/GA records were physically evaluated before the intentional switch.
# Replaying those exact candidate IDs avoids duplicate physical computation.
partial=[r for r in prior if r["grammar"]=="hold" and r["method"]=="GA"]
if (args.family,args.method)!=("hold","GA"): completed+=partial
replay={r["candidate_id"]:r for r in partial} if (args.family,args.method)==("hold","GA") else {}
cache={r["physical_program_key"]:(r,serial) for r in completed}
def load_trace(r,where):
    f=where/"traces"/(r["candidate_id"]+".npz")
    if not f.exists():return {}
    with np.load(f,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def evaluator(protocol,cid):
    key=physical_program_key(protocol)
    if cid in replay:
        r=replay[cid]
        assert key==r["physical_program_key"],"Replayed protocol differs from serial protocol"
        cache[key]=(r,serial)
        return copy.deepcopy(r),load_trace(r,serial)
    if key in cache:
        r,where=cache[key];new=copy.deepcopy(r);new.update(candidate_id=cid,cache_hit=True,actual_simulation=False,cached_from=r["candidate_id"],original_wall_s=r.get("wall_s"),wall_s=0.0)
        cache[key]=(new,out)
        return new,load_trace(r,where)
    record,trace=evaluate_protocol(protocol,context,cid)
    record.update(cache_hit=False,actual_simulation=True,physical_program_key=key)
    cache[key]=(copy.deepcopy(record),out)
    return record,trace
result=run_campaign(args.family,args.method,cfg,evaluator,42,initial_records=initial,journal=journal)
assert len(journal.records)==120 and len(journal.proposals)==1920 and len(journal.generations)==20
# Replayed GA prefix is checked for exact candidate choices and genes.
if replay:
    assert set(replay).issubset({r["candidate_id"] for r in journal.records})
save_json(out/"campaign_result.json",{k:v for k,v in result.items() if k not in {"history","proposals"}})
journal.finalize("completed",completed_campaigns=1,actual_candidate_simulator_calls=sum(bool(r["actual_simulation"]) for r in journal.records),calibration_simulator_calls=context.calibration["simulator_calls"])
