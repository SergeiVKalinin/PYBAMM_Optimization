"""Execution-only scheduler for independent FULL V2 campaigns; scientific source unchanged."""
from pathlib import Path
from datetime import datetime,timezone
import concurrent.futures,copy,hashlib,json,os,shutil,subprocess,sys,time
import numpy as np
from reporting import RunJournal,save_json,read_jsonl,report_run,make_results_zip
from orchestration import budget_summary
from github_export import preflight_publish,publish_results
def execute_study_parallel(cfg,run_dir,source_dir,serial_prefix,worker_script,max_workers=6):
    cfg=copy.deepcopy(cfg);run_dir=Path(run_dir);source_dir=Path(source_dir);serial=Path(serial_prefix);worker_script=Path(worker_script).resolve()
    assert cfg==json.loads((serial/"config.json").read_text()),"Parallel execution must preserve serial FULL config"
    began=time.perf_counter(); work=serial.parent;shards=work/"campaigns";shards.mkdir(exist_ok=True)
    for name,digest in json.loads((serial/"source_hashes.json").read_text()).items():
        assert hashlib.sha256((source_dir/name).read_bytes()).hexdigest()==digest
        assert hashlib.sha256((worker_script.parent/name).read_bytes()).hexdigest()==digest
    original=read_jsonl(serial/"evaluations.jsonl")
    original_generations=read_jsonl(serial/"generations.jsonl")
    original_proposals=read_jsonl(serial/"proposals.jsonl")
    initial=[r for r in original if r["method"]=="initial"];assert len(initial)==24
    first=[r for r in original if (r["grammar"],r["method"])==("hold","Random")];assert len(first)==120
    assert sum(g["grammar"]=="hold" and g["method"]=="Random" for g in original_generations)==20
    tasks=[(g,m) for g in cfg["grammars"] for m in cfg["methods"] if (g,m)!=("hold","Random")]
    def worker(task):
        g,m=task;folder=shards/(g+"_"+m); log=work/(g+"_"+m+".log")
        if (folder/"campaign_result.json").exists():return task
        env=os.environ.copy();env.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",PYBAMM_DISABLE_TELEMETRY="true")
        with log.open("w") as f:
            proc=subprocess.run([sys.executable,"-u",str(worker_script),str(serial),str(folder),g,m],cwd=worker_script.parent,env=env,stdout=f,stderr=subprocess.STDOUT)
        if proc.returncode!=0: raise RuntimeError(f"{g}/{m} worker failed ({proc.returncode}): {log}")
        return task
    print(f"FULL V2: retaining 24 common initial simulations and 20 completed hold/Random generations; dispatching {len(tasks)} independent campaigns to {max_workers} workers.",flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        future={pool.submit(worker,t):t for t in tasks}
        for f in concurrent.futures.as_completed(future):
            print("Completed",f.result(),flush=True)
    # Merge in the canonical source notebook's order. All traces copied without changing bytes.
    assert not (run_dir/"evaluations.jsonl").exists(),"Consolidation requires a clean output directory."
    journal=RunJournal(run_dir,cfg)
    target=run_dir/"source_code";target.mkdir(exist_ok=True)
    for f in source_dir.glob("*.py"):shutil.copyfile(f,target/f.name)
    shutil.copyfile(worker_script,target/worker_script.name)
    hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(source_dir.glob("*.py"))}
    save_json(run_dir/"source_hashes.json",hashes)
    for name in ("calibration.json","mechanisms.json","budget.json"):
        shutil.copyfile(serial/name,run_dir/name)
    shutil.copyfile(serial/"figures"/"grammar_gallery.png",run_dir/"figures"/"grammar_gallery.png")
    preflight_publish(run_dir,cfg)
    def add_record(r,folder):
        trace=folder/"traces"/(r["candidate_id"]+".npz")
        if trace.is_file():shutil.copyfile(trace,run_dir/"traces"/trace.name)
        return journal.save_evaluation(r,protocol=r["protocol"])
    for r in initial:add_record(r,serial)
    campaigns=[];all_history=[]
    for g in cfg["grammars"]:
        for m in cfg["methods"]:
            key=(g,m)
            if key==("hold","Random"):
                folder=serial;records=first
                props=[r for r in original_proposals if (r["grammar"],r["method"])==key]
                gens=[r for r in original_generations if (r["grammar"],r["method"])==key]
                result={"grammar":g,"method":m,"seed":42,"generations":gens,"new_simulator_attempts":sum(r["actual_simulation"] for r in records),"selected_evaluator_calls":120,"wall_s":gens[-1]["campaign_wall_s"]}
            else:
                folder=shards/(g+"_"+m)
                records=read_jsonl(folder/"evaluations.jsonl"); props=read_jsonl(folder/"proposals.jsonl");gens=read_jsonl(folder/"generations.jsonl")
                result=json.loads((folder/"campaign_result.json").read_text())
            assert len(records)==120 and len(props)==1920 and len(gens)==20
            ckpt=folder/"checkpoint"/(g+"_"+m+"_42.json")
            ckpt_data=json.loads(ckpt.read_text());assert ckpt_data["generation"]==20 and len(ckpt_data["history"])==144
            history=ckpt_data["history"]
            for h in history:
                cid=h["candidate_id"]
                trace_folder=serial if h["generation"]==0 else folder
                h["trace_path"]=f"traces/{cid}.npz" if (trace_folder/"traces"/(cid+".npz")).is_file() else None
            result.update(history=history,proposals=props)
            for r in records:add_record(r,folder)
            journal.save_proposals(props)
            for gen in gens:journal("generation",gen)
            (run_dir/"checkpoint").mkdir(exist_ok=True);shutil.copyfile(ckpt,run_dir/"checkpoint"/ckpt.name)
            campaigns.append(result);all_history.extend(history)
    assert len(journal.records)==1464 and len(journal.proposals)==23040 and len(journal.generations)==240
    save_json(run_dir/"campaigns.json",[{k:v for k,v in r.items() if k not in {"history","proposals"}} for r in campaigns])
    save_json(run_dir/"parallel_execution.json",{"execution_backend":"11 independent subprocess campaigns, exact original V2 run_campaign per task","max_workers":max_workers,"shared_initial_candidates":24,"retained_serial_campaign":"hold/Random","replayed_existing_hold_GA_candidates":sum(r["grammar"]=="hold" and r["method"]=="GA" for r in original),"source_notebook_unchanged":True,"cross_campaign_cache_scope":"Serial shared prefix plus per-campaign cache; some cross-worker duplicates may be physically re-evaluated; all actual calls reported.","additional_worker_calibration_calls":2*len(tasks),"original_fixed_full_configuration":True,"checkpoint_recovery":"Recovered completed worker checkpoints following execution-environment reconnect; no candidate simulations repeated during consolidation. Normalized missing history trace paths for representative plots."})
    summary=report_run(run_dir,journal.records,journal.proposals,journal.protocols,cfg,campaign_history=all_history)
    consolidation_wall=time.perf_counter()-began
    original_start=datetime.fromisoformat(json.loads((serial/"manifest.json").read_text())["created_utc"])
    simulation_end=max(datetime.fromisoformat(json.loads((shards/(g+"_"+m)/"manifest.json").read_text())["updated_utc"]) for g,m in tasks)
    wall=(datetime.now(timezone.utc)-original_start).total_seconds()
    manifest=journal.finalize("completed",total_wall_s=wall,actual_candidate_simulator_calls=sum(bool(r["actual_simulation"]) for r in journal.records),cache_hits=sum(bool(r["cache_hit"]) for r in journal.records),calibration_simulator_calls=2+2*len(tasks),logical_campaign_records=len(all_history),completed_campaigns=len(campaigns),parallel_execution=True,created_utc=original_start.isoformat(),consolidation_wall_s=consolidation_wall,simulation_wall_elapsed_s=(simulation_end-original_start).total_seconds(),serial_prefix_wall_s=original_generations[-1]["campaign_wall_s"]+original_generations[19]["campaign_wall_s"])
    archive=make_results_zip(run_dir);publication=publish_results(run_dir,cfg,stage="completed");save_json(run_dir/"publication_receipt.json",publication);archive=make_results_zip(run_dir)
    print("Scientific FULL execution complete:",manifest["actual_candidate_simulator_calls"],"candidate simulator calls",flush=True)
    return dict(run_dir=str(run_dir),campaigns=campaigns,records=journal.records,campaign_history=all_history,proposals=journal.proposals,summary=summary,manifest=manifest,archive=str(archive),publication=publication)
