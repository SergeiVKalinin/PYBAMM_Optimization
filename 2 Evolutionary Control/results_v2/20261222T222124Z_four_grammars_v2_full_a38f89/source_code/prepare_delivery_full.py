from pathlib import Path
import collections, hashlib, json, shutil
import nbformat
import numpy as np
from grammar import validate_protocol,execution_segments
from physics import applied_command
from reporting import save_json,refresh_manifest,make_results_zip
here=Path(__file__).resolve().parent
run=next(p for p in (here/"results_v2").glob("*_v2_full_*") if p.is_dir())
manifest=json.loads((run/"manifest.json").read_text())
assert manifest["status"]=="completed",manifest
executed=here/"Evolutionary_Grammar_Search_V2_executed_full.ipynb"
nb=nbformat.read(executed,as_version=4)
codes=[c for c in nb.cells if c.cell_type=="code"]
assert all(c.execution_count is not None for c in codes)
assert not [o for c in codes for o in c.outputs if o.output_type=="error"]
source=nbformat.read(here/"Evolutionary_Grammar_Search_V2.ipynb",as_version=4)
# The scheduler-only execution copy changes only the configuration cell and execution call.
assert len(source.cells)==len(nb.cells)
changed=[i for i,(a,b) in enumerate(zip(source.cells,nb.cells)) if a.source!=b.source]
assert changed==[1,27],changed
assert 'RUN_PROFILE = "FULL"' in nb.cells[1].source
assert "execute_study_parallel" in nb.cells[27].source
assert nb.metadata.get("parallel_execution")

cfg=json.loads((run/"config.json").read_text())
rows=[json.loads(x) for x in (run/"evaluations.jsonl").read_text().splitlines()]
gens=[json.loads(x) for x in (run/"generations.jsonl").read_text().splitlines()]
props=[json.loads(x) for x in (run/"proposals.jsonl").read_text().splitlines()]
assert len(gens)==240 and len(props)==23040 and len(rows)==1464
assert len({r["candidate_id"] for r in rows})==1464
assert len({r["candidate_id"] for r in props})==23040
serial=here/"parallel_work"/run.name/"serial_prefix"
prior_props=[json.loads(x) for x in (serial/"proposals.jsonl").read_text().splitlines()]
final_props={r["candidate_id"]:r for r in props}
for prior in prior_props:
    now=final_props[prior["candidate_id"]]
    assert prior["protocol_key"]==now["protocol_key"] and prior["selected"]==now["selected"],"Serial-prefix replay diverged"
prior_rows=[json.loads(x) for x in (serial/"evaluations.jsonl").read_text().splitlines()]
final_rows={r["candidate_id"]:r for r in rows}
for prior in prior_rows:
    now=final_rows[prior["candidate_id"]]
    for k in ("physical_program_key","status","elapsed_s","final_soc","gross_mAh","finish_voltage_V"):
        assert prior[k]==now[k],(prior["candidate_id"],k,prior[k],now[k])

for p in props:
    proto=p["protocol"]
    validate_protocol(proto,cfg)
    segs=execution_segments(proto,cfg)
    assert segs[-1]["stage"]=="cv_finish" and segs[-1]["mode"]=="V"
    assert abs(sum(s["duration_s"] for s in segs)-10800)<1e-7
    assert segs[-1]["duration_s"]>=60-1e-6
    assert np.allclose(applied_command(segs[-1],proto["grammar"],np.linspace(0,1,101),5),proto["finish_voltage_V"])
for g in gens:
    pool=[p for p in props if all(p[k]==g[k] for k in ["grammar","method","seed","generation"])]
    selected=[p for p in pool if p["selected"]]
    assert len(pool)==96 and len(selected)==6
    assert all(p["protocol"]["grammar"]==g["grammar"] for p in pool)
    if g["dkl_active"]:
        assert {p["candidate_id"] for p in sorted(pool,key=lambda p:p["acquisition"],reverse=True)[:4]} == {p["candidate_id"] for p in selected if p["selection_reason"]=="ucb_top"}
        assert len([p for p in selected if p["selection_reason"]=="random_exploration"])==2
for filename,digest in json.loads((run/"source_hashes.json").read_text()).items():
    assert hashlib.sha256((run/"source_code"/filename).read_bytes()).hexdigest()==digest
    assert hashlib.sha256((here/filename).read_bytes()).hexdigest()==digest
actual=[r for r in rows if r["actual_simulation"]]
cap_violations=[]
for r in rows:
    assert r["elapsed_s"]<=10800+1e-4
    assert r["planned_duration_s"]<=10800+1e-4
    if r["max_V"] is not None and r["max_V"]>5.00001:
        cap_violations.append({"candidate_id":r["candidate_id"],"max_V":r["max_V"],"status":r["status"]})
        assert r["status"]=="voltage_ceiling_violation" and not r["target_reached"]
    assert r["max_applied_voltage_command_V"] is None or r["max_applied_voltage_command_V"]<=5.00001
    assert r["finish_duration_executed_s"]<=r["finish_budget_s"]+1e-4
    if r["status"]=="target_reached": assert r["target_reached"]
    tracefile=run/"traces"/(r["candidate_id"]+".npz")
    if tracefile.is_file():
        with np.load(tracefile) as d:
            assert np.max(d["t_s"])-np.min(d["t_s"])<=10800+1e-4
            if np.max(d["V_V"])>5.00001: assert r["status"]=="voltage_ceiling_violation"
            cv=d["is_cv_finish"].astype(bool)
            if cv.any(): assert np.allclose(d["command"][cv],r["finish_voltage_V"],atol=1e-8) and np.all(d["mode"][cv]==1)
validation=run/"validation"; validation.mkdir(exist_ok=True)
shutil.copyfile(here/"validation_v2_full.json",validation/"physics_and_genetics.json")
shutil.copytree(here/"validation_traces_full",validation/"traces",dirs_exist_ok=True)
shutil.copyfile(here/"validate_v2_full.py",run/"source_code"/"validate_v2_full.py")
shutil.copyfile(executed,run/"executed_full.ipynb")
shutil.copyfile(here/"parallel_execute_full.py",run/"source_code"/"parallel_execute_full.py")
shutil.copyfile(here/"prepare_delivery_full.py",run/"source_code"/"prepare_delivery_full.py")
audit={"passed":True,"code_cells_executed":len(codes),"cell_errors":0,"execution_engine":nb.metadata.get("execution_engine"),"seed":42,"campaigns_completed":len(gens)//20,"generation_batches":len(gens),"proposal_records":len(props),"evaluation_ledger_records":len(rows),"actual_candidate_simulator_calls":len(actual),"cache_hits":len(rows)-len(actual),"actual_status_counts":dict(collections.Counter(r["status"] for r in actual)),"dkl_active_batches":sum(g["dkl_active"] for g in gens),"ucb_top_selections":sum(g["prioritized_count"] for g in gens),"max_elapsed_s":max(r["elapsed_s"] for r in actual),"max_observed_voltage_V":max(r["max_V"] for r in actual if r["max_V"] is not None),"actual_finish_entered":sum(r["finish_entered"] for r in actual),"actual_clipped_candidates":sum(r["clipped_voltage_samples"]>0 for r in actual),"actual_completed_in_cv":sum(r["target_reached"] and r["finish_entered"] for r in actual),"all_proposals_have_cv_gene_and_valid_time_budget":True,"all_recorded_voltage_and_duration_caps_passed":not cap_violations,"cap_violations":cap_violations,"full_search_executed":True,"execution_parallelized":True,"parallel_execution_metadata":json.loads((run/"parallel_execution.json").read_text()),"canonical_embedded_sources_unchanged":True,"serial_prefix_proposals_replay_verified":len(prior_props),"serial_prefix_evaluations_verified":len(prior_rows)}
save_json(validation/"execution_audit.json",audit)
delivery={"method":"Authenticated ChatGPT GitHub connector","repository":"SergeiVKalinin/PYBAMM_Optimization","branch":"main","path":"2 Evolutionary Control/results_v2/"+run.name,"note":"Notebook runtime had no GitHub secret; publication is through the connector."}
save_json(run/"delivery.json",delivery)
index=run/"README.md"
index.write_text(f"""# V2 FULL execution results

- [V2 source notebook](../../Evolutionary_Grammar_Search_V2.ipynb)
- [Execution report](report.md)
- [Execution audit](validation/execution_audit.json)
- [Physical and genetic validation (FULL mesh)](validation/physics_and_genetics.json)
- [Executed notebook](executed_full.ipynb)
- [Complete run folder](./)

Completed {audit['campaigns_completed']} campaigns, {audit['code_cells_executed']} code cells, {audit['proposal_records']} proposals and {len(actual)} actual candidate simulations. Target reached in {audit['actual_status_counts'].get('target_reached',0)}; outcomes: {audit['actual_status_counts']}.

The execution-only scheduler ran independent grammar/optimizer campaigns concurrently, retaining the same V2 source modules, the shared initial library, seed, FULL settings, and search routines. The canonical self-contained notebook is unchanged. See [parallel execution provenance](parallel_execution.json) and source_code/parallel_execute_full.py.

The configurable 180-minute horizon and applied 5 V ceiling were audited across the run; see the execution audit for any model-response voltage violations. A separate CV voltage gene is included in every proposal; numerical or model-event failures are retained, not converted to successful charges. This is a simulation-only FULL exploration, not validated cell charging guidance.
""")
logs=run/"execution_logs"; logs.mkdir(exist_ok=True)
for f in (here/"parallel_work"/run.name).glob("*.log"):shutil.copyfile(f,logs/f.name)
for f in ("full_run.log","parallel_full_run.log","validation_full.log"):shutil.copyfile(here/f,logs/f)
refresh_manifest(run,status="completed",delivery_method=delivery["method"],validation_artifacts="validation/")
archive=make_results_zip(run)
prefix="2 Evolutionary Control/results_v2/"+run.name
files=[{"local":str(p),"path":prefix+"/"+p.relative_to(run).as_posix(),"size":p.stat().st_size} for p in sorted(run.rglob("*")) if p.is_file() and not p.is_symlink() and p.suffix not in {".pyc",".tmp"}]
save_json(here/"delivery_files_full.json",files)
print(json.dumps({"audit":audit,"files":len(files),"total_bytes":sum(f["size"] for f in files),"archive_bytes":archive.stat().st_size},indent=2))
