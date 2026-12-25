"""Validate completed LIGHT resume with every scientific-work entry point blocked.

This helper waits for the real delivered notebook to finish. It never changes
source or scientific settings, and the resumed routine may only refresh its
ordinary operational manifest/publication/archive bookkeeping.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch


ROOT=Path(__file__).resolve().parent
VALIDATION=ROOT/"validation_runs"
EXPECTED_RUN="20261225T191337Z_active_v4_light_6f22bd"
JOURNALS=("evaluations.jsonl","proposals.jsonl","candidate_pool_index.jsonl",
          "planned_experiments.jsonl","posterior_history.jsonl","physical_attempts.jsonl")
SCIENCE_DIRECTORIES=("traces","parameter_features","parameter_posteriors","candidate_pools",
                     "source_code","seed_designs","frozen_forecasts","posteriors")
SCIENCE_FILES=JOURNALS+("functional_parameter_grid.json","source_hashes.json","summary.json","budget.json")


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot_science(run_dir):
    files={path for name in SCIENCE_FILES if (path:=run_dir/name).exists()}
    for name in SCIENCE_DIRECTORIES:
        folder=run_dir/name
        if folder.exists():files.update(path for path in folder.rglob("*") if path.is_file() and "__pycache__" not in path.parts)
    return {path.relative_to(run_dir).as_posix():sha(path) for path in sorted(files)}


def wait_for_notebook(max_wait,poll):
    receipt=VALIDATION/"notebook_execution_receipt.json"
    began=time.monotonic()
    while True:
        if receipt.exists():
            try:data=json.loads(receipt.read_text())
            except json.JSONDecodeError:data={}
            if data.get("status")=="failed":
                raise RuntimeError("Real notebook validation failed; completed resume cannot be tested")
            if data.get("status")=="completed":return data
        if time.monotonic()-began>=max_wait:
            raise TimeoutError("Real notebook has not completed within the validation wait")
        time.sleep(min(poll,max_wait-(time.monotonic()-began)))


def validate(notebook_receipt):
    candidate=Path(notebook_receipt["run_dir"])
    run_dir=(candidate if candidate.is_absolute() else VALIDATION/candidate).resolve()
    if run_dir.name!=EXPECTED_RUN:
        raise ValueError("Receipt refers to a different real LIGHT run")
    config=json.loads((run_dir/"config.json").read_text())
    if config.get("profile")!="LIGHT":raise ValueError("Expected the real LIGHT profile")
    if config["github"]["mode"]!="off":raise ValueError("Resume validation is local only")
    if json.loads((run_dir/"manifest.json").read_text()).get("status")!="completed":
        raise ValueError("Run manifest is not completed")
    source=run_dir/"source_code"
    sys.path.insert(0,str(source))
    import ah_run
    import ah_restore
    from ah_parameter_io import verify_parameter_sidecars
    from ah_reporting import read_jsonl
    counts={"build_physics":0,"evaluate_protocol":0,"fit_response_dkl":0,
            "_fit_bank":0,"propose_informative":0,"propose_random":0}
    def blocked(name):
        def fail(*args,**kwargs):
            counts[name]+=1
            raise AssertionError("Completed resume attempted new scientific work: "+name)
        return fail
    before=snapshot_science(run_dir)
    attempts_before=sum(row["event"]=="started" for row in read_jsonl(run_dir/"physical_attempts.jsonl"))
    started=time.perf_counter()
    with ExitStack() as patches:
        for name in counts:patches.enter_context(patch.object(ah_run,name,blocked(name)))
        result=ah_run.execute_study(config,run_dir,source_dir=source,resume=True)
    elapsed=time.perf_counter()-started
    after=snapshot_science(run_dir)
    if before!=after:
        changed=sorted(set(before)^set(after)|{name for name in before.keys()&after.keys() if before[name]!=after[name]})
        raise AssertionError("Completed resume altered scientific files: "+repr(changed))
    if any(counts.values()):raise AssertionError("Unexpected scientific entry-point calls")
    attempts_after=sum(row["event"]=="started" for row in read_jsonl(run_dir/"physical_attempts.jsonl"))
    if attempts_after!=attempts_before:raise AssertionError("Physical attempt journal changed")
    ah_restore.verify_integrity(run_dir)
    ah_restore.verify_journal_traces(run_dir,result["records"])
    verify_parameter_sidecars(run_dir,result["records"],result["history"],config)
    return {
        "status":"passed",
        "scope":"Real completed V4 LIGHT checkpoint resumed with physical, hypothesis-fit, DKL and selection entry points replaced by failure sentinels",
        "run_id":run_dir.name,"run_dir":str(run_dir),
        "new_physical_calls":0,"new_physics_contexts":0,"new_model_fits":0,
        "new_hypothesis_fits":0,"new_selections":0,"entry_point_calls":counts,
        "journals_unchanged":True,"scientific_files_unchanged":True,
        "verified_journals":list(JOURNALS),"verified_scientific_files":len(before),
        "scientific_file_hashes":before,
        "trace_integrity_verified":True,"parameter_sidecars_verified":True,
        "wall_s":elapsed,"physical_candidate_attempts":attempts_after,
        "logical_observations":len(result["records"]),
        "posterior_snapshots":len(result["history"]),
        "notebook_sha256":notebook_receipt["notebook_sha256"],
    }


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--wait-seconds",type=float,default=3600.)
    parser.add_argument("--poll-seconds",type=float,default=30.)
    args=parser.parse_args()
    if not 1<=args.poll_seconds<=60:raise ValueError("Polling interval must be 1–60 seconds")
    notebook_receipt=wait_for_notebook(args.wait_seconds,args.poll_seconds)
    receipt=validate(notebook_receipt)
    path=VALIDATION/"completed_resume_receipt.json"
    temporary=path.with_name(path.name+".tmp")
    temporary.write_text(json.dumps(receipt,indent=2)+"\n");temporary.replace(path)
    print(json.dumps({k:v for k,v in receipt.items() if k!="scientific_file_hashes"},indent=2),flush=True)


if __name__=="__main__":main()
