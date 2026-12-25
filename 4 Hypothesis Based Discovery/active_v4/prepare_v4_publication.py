"""Validate complete V4 artifacts and prepare hash-addressed GitHub files."""
from pathlib import Path
from collections import Counter
import csv, gzip, hashlib, json, re, shutil, sys
import nbformat
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from ah_restore import verify_integrity, write_integrity_manifest
from ah_parameter_io import verify_parameter_sidecars


def verify_parameter_outputs(run, history, records):
    """Gate publication on the complete default LIGHT parameter deliverables."""
    from PIL import Image
    snapshots={(h['campaign'],int(h['round'])):h for h in history}
    campaigns={r['campaign'] for r in records}
    assert len(campaigns)==12 and len(snapshots)==len(history)==120
    assert set(snapshots)=={(campaign,generation) for campaign in campaigns for generation in range(-1,9)}
    metadata={r['campaign']:(r.get('campaign_grammar',r.get('grammar')),r['policy'],int(r['seed']))
              for r in records}
    model_keys={(campaign,generation,m['hypothesis'])
                for (campaign,generation),h in snapshots.items() for m in h['models']}
    structural_keys={(campaign,generation,m['hypothesis'],p['name'])
                     for (campaign,generation),h in snapshots.items()
                     for m in h['models'] for p in m['functional_parameters']}
    assert len(model_keys)==480 and len(structural_keys)==1200
    required_columns={'campaign','round','generation','grammar','policy','seed','hypothesis',
                      'n_learning','parameter_grid_id','parameter_nodes_per_hypothesis'}
    specifications={
        'functional_parameter_history.csv':(1200,structural_keys,
            {'parameter','mean','median','low95','high95','prior_low','prior_high','boundary_mass'}),
        'calibration_parameter_history.csv':(480,model_keys,
            {'mean_positive_slope','slope_low95','slope_high95','mean_discrepancy_variance',
             'variance_low95','variance_high95'}),
        'parameter_resolution_history.csv':(480,model_keys,
            {'parameter_ess','parameter_ess_fraction','parameter_max_weight','grid_resolution_warning'})}
    table_counts={}
    for filename,(count,expected_keys,columns) in specifications.items():
        path=run/filename
        assert path.is_file() and not path.is_symlink(), filename
        with path.open(newline='') as stream:
            reader=csv.DictReader(stream)
            assert required_columns|columns <= set(reader.fieldnames or []), filename
            material=list(reader)
        assert len(material)==count, (filename,len(material),count)
        keys=[]
        for row in material:
            generation=int(row['generation']);snapshot=snapshots[(row['campaign'],int(row['round']))]
            assert generation==int(row['round']), (filename,'generation differs from round',row)
            assert (row['grammar'],row['policy'],int(row['seed']))==metadata[row['campaign']], filename
            assert int(row['n_learning'])==int(snapshot.get('n_learning',snapshot.get('n_observations'))), filename
            assert row['parameter_grid_id']==snapshot['parameter_grid_id'], filename
            assert int(row['parameter_nodes_per_hypothesis'])==int(snapshot['parameter_nodes_per_hypothesis']), filename
            key=(row['campaign'],generation,row['hypothesis'])
            keys.append(key+(row['parameter'],) if 'parameter' in columns else key)
        assert len(set(keys))==count and set(keys)==expected_keys, filename
        table_counts[filename]=len(material)
    diagnostics=json.loads((run/'parameter_learning_diagnostics.json').read_text())
    assert diagnostics['enabled'] and diagnostics['parameter_rows']==1200
    for field,filename in [('parameter_history','functional_parameter_history.csv'),
                           ('calibration_history','calibration_parameter_history.csv'),
                           ('resolution_history','parameter_resolution_history.csv')]:
        assert diagnostics[field]==filename, field
    assert diagnostics['figure_folder']=='figures/parameters'
    hypotheses=('c042','c008','charge_gated','memory')
    suffixes=[h+'_functional_parameters.png' for h in hypotheses]+['calibration_parameters.png']
    defaults={'epsilon_mixture_seed42_'+suffix for suffix in suffixes}
    expected_figures={campaign+'_'+kind+'_parameters.png' for campaign in campaigns
                      for kind in ('functional','calibration')}
    expected_figures.update(policy+'_seed'+str(seed)+'_'+suffix
                            for grammar,policy,seed in set(metadata.values()) for suffix in suffixes)
    listed=diagnostics['figures']
    assert len(set(listed))==len(listed) and expected_figures <= set(listed)
    assert len(defaults)==5 and defaults <= set(listed)
    folder=run/'figures/parameters'
    for filename in listed:
        assert Path(filename).name==filename and filename.endswith('.png'), filename
        path=folder/filename
        assert path.is_file() and not path.is_symlink(), filename
        with Image.open(path) as image:
            assert image.format=='PNG' and min(image.size)>0, filename
            image.verify()
    required_paths=set(specifications)|{'parameter_learning_diagnostics.json'}
    required_paths.update('figures/parameters/'+name for name in listed)
    return {'parameter_table_count':len(table_counts),'parameter_table_rows':table_counts,
            'parameter_plot_count':len(listed),'parameter_default_grouped_plot_count':len(defaults),
            'parameter_default_grouped_plots':sorted('figures/parameters/'+name for name in defaults),
            'parameter_generation_values':list(range(-1,9))}, required_paths


receipt=json.loads((ROOT/'validation_runs/notebook_execution_receipt.json').read_text())
assert receipt['status']=='completed'
run=Path(receipt['run_dir'])
def rows(name):
    return [json.loads(s) for s in (run/name).read_text().splitlines() if s.strip()]
records=rows('evaluations.jsonl');history=rows('posterior_history.jsonl')
pools=rows('candidate_pool_index.jsonl');proposals=rows('proposals.jsonl')
physical=[r for r in records if r.get('actual_simulation')]
cfg=json.loads((run/'config.json').read_text())
manifest=json.loads((run/'manifest.json').read_text())
assert manifest['status']=='completed'
assert len(records)==480 and len(physical)==128 and len(history)==120
assert Counter(r['stage'] for r in physical)=={'initial':16,'active':96,'heldout':16}
assert len({r['physical_observation_id'] for r in records})==128
assert len(pools)==len(proposals)==96
for campaign in sorted({r['campaign'] for r in records}):
    assert Counter(r['stage'] for r in records if r['campaign']==campaign)=={'initial':16,'active':8,'heldout':16}
for h in history:
    p=np.array(h['weights']);q=np.array(h['design_weights']);eps=h['design_epsilon']
    np.testing.assert_allclose(q,(1-eps)*p+eps/4,rtol=1e-12,atol=1e-14)
    assert sum(len(m['functional_parameters']) for m in h['models'])==10
    assert h.get('parameter_posterior_path')
verify_parameter_sidecars(run,records,history,cfg)
pool_count=0
for item in pools:
    path=run/item['path']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
    with gzip.open(path,'rt') as stream: material=[json.loads(s) for s in stream if s.strip()]
    assert len(material)==item['rows']
    assert sum(bool(r.get('selected')) for r in material)==1
    pool_count+=len(material)
source_hashes=json.loads((run/'source_hashes.json').read_text())
assert len(source_hashes)==15
source_cell_normalized=[]
for name,digest in source_hashes.items():
    assert hashlib.sha256((run/'source_code'/name).read_bytes()).hexdigest()==digest
    working=(ROOT/'src'/name).read_bytes()
    # build_notebook.code() strips trailing cell whitespace and appends one
    # newline; %%writefile saves that exact body. Verify this deterministic
    # serialization, without ignoring any executable source differences.
    canonical=working.rstrip()+b'\n'
    assert hashlib.sha256(canonical).hexdigest()==digest, name+' changed after validation'
    if working!=canonical:source_cell_normalized.append(name)
nb_path=ROOT/'deliverable/Active_Hypothesis_GA_DKL_v4.ipynb'
assert hashlib.sha256(nb_path.read_bytes()).hexdigest()==receipt['notebook_sha256']
nb=nbformat.read(nb_path,as_version=4)
code=[c.source for c in nb.cells if c.cell_type=='code']
assert len(receipt['cells'])==len(code) and all(c['status']=='completed' for c in receipt['cells'])
testlog=(ROOT/'unit_validation.log').read_text()
assert re.search(r'Ran 63 tests',testlog) and testlog.rstrip().endswith('OK')
resume=json.loads((ROOT/'validation_runs/completed_resume_receipt.json').read_text())
assert resume['status']=='passed' and resume['new_physical_calls']==0
parameter_outputs,required_parameter_paths=verify_parameter_outputs(run,history,records)

validation=ROOT/'deliverable/validation_v4';validation.mkdir(exist_ok=True)
receipt['publication_method']='Local notebook execution with GITHUB_MODE=off; published afterward through authorized GitHub connector. Delivered default remains required.'
receipt['executable_cells_sha256']=hashlib.sha256(json.dumps(code).encode()).hexdigest()
(validation/'notebook_execution_receipt.json').write_text(json.dumps(receipt,indent=2,default=str)+'\n')
for source,dest in [(ROOT/'unit_validation.log','unit_tests.log'),
                    (ROOT/'validation_runs/completed_resume_receipt.json','completed_resume_receipt.json'),
                    (ROOT/'validation_aux/profile_preservation.json','profile_preservation.json'),
                    (ROOT/'validation_aux/parameter_search_integration.json','parameter_search_integration.json'),
                    (ROOT/'validation_aux/parameter_figure_validation.json','parameter_figure_validation.json'),
                    (ROOT/'validation_aux/parameter_search_full_numerical.json','parameter_search_full_numerical.json')]:
    shutil.copyfile(source,validation/dest)
summary=json.loads((run/'summary.json').read_text())
details={}
for policy in cfg['policies']:
    group=[r for r in physical if r['stage']=='active' and r['policy']==policy]
    details[policy]={'attempts':len(group),'eligible':sum(bool(r.get('eligible_damage')) for r in group)}
result={'status':'passed','scope':'Complete default LIGHT notebook; FULL numerical search smoke only',
    'unit_tests_passed':63,'code_cells_executed':len(code),'run_id':run.name,
    'physical_candidate_attempts':128,'logical_observations':480,'campaigns':12,
    'adaptive_generations_per_campaign':8,'candidate_pool_files':96,'candidate_rows':pool_count,
    'functional_parameters_per_family':{'c042':3,'c008':4,'charge_gated':1,'memory':2},
    'parameter_prior_nodes_per_family':256,'parameter_design_representatives_per_family':8,
    'parameter_posterior_snapshots':len(history),'source_modules_verified':len(source_hashes),
    'source_cell_serialization':'Notebook cells normalize trailing whitespace to one newline; saved executed-source hashes verified exactly',
    'source_files_with_trailing_cell_normalization':source_cell_normalized,
    'physical_statuses':dict(Counter(r['status'] for r in physical)),
    'policy_diagnostics':details,'physical_validation':receipt.get('validation',{}),
    'full_6000_attempt_study_executed':False,'run_relative_path':'../results_v4/'+run.name,
    'numerical_inference':'Finite Sobol prior quadrature; complete grid for observed evidence, representative mixture for acquisition',
    'parameter_history':'Means, medians, 95% intervals, ESS and boundary mass, compressed full posterior weights',
    'unchanged_physical_search_settings':'See profile_preservation.json'}
result.update(parameter_outputs)
(validation/'validation_summary.json').write_text(json.dumps(result,indent=2,default=str)+'\n')
text=f'''# V4 implementation validation

The complete default LIGHT notebook executed successfully: **128 physical candidate
attempts**, **480 logical campaign records**, and **12 campaigns with 8 adaptive
experimental generations each**. Its {len(code)} executable cells completed.

[Complete LIGHT results](../results_v4/{run.name}/) · [Execution receipt](notebook_execution_receipt.json) · [Validation summary](validation_summary.json)

Only GitHub publication was disabled in the local execution environment. Artifacts
were subsequently published through the authorized GitHub connector. The notebook
retains its required-GitHub default. Its delivered checksum matches execution.

## Verification

- 63 unit, inference, search, persistence and recovery tests passed.
- Genuine charge-gate, onset and memory-time posterior updates are checked.
- Complete-grid evidence agrees with the analytic NIG model for identical nodes;
  sequential predictive/evidence identities are verified.
- Parameter-aware DKL has coherent repeated-node predictions and exact
  current-only charge gates at each sampled threshold.
- Shared observations, updates before selection, reserved-test exclusion,
  interrupted-action replay, and sidecar corruption rejection are tested.
- Completed real LIGHT resume performs zero physical evaluations, zero DKL fits,
  zero selections, and leaves scientific journals unchanged.
- FULL-sized DKL and a full 768-candidate GA round were checked on synthetic
  electrical records, separately from physical battery validation.
- Five physical smoke probes retain the original FULL-order algebra checks,
  including degree-five Lagrange and four-harmonic Fourier waveforms.

The 6,000-attempt FULL scientific study was not executed here. LIGHT verifies
implementation and does not establish a physical winner. Priors, finite-grid
resolution, held-out adequacy, and surrogate calibration remain explicit
diagnostics. Plots use the outer experimental generation; the posterior is
frozen within each inner GA search.
'''
(validation/'README.md').write_text(text)
write_integrity_manifest(run);verify_integrity(run)

prefix='4 Hypothesis Based Discovery/'
files=[]
def add(path,destination):
    data=path.read_bytes()
    files.append({'local':str(path.resolve()),'path':prefix+destination,'bytes':len(data),
                  'sha256':hashlib.sha256(data).hexdigest(),
                  'git_blob_sha':hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()})
for name in ['Active_Hypothesis_GA_DKL_v4.ipynb','README.md','README_Active_Hypothesis_V4.md']:
    add(ROOT/'deliverable'/name,name)
add(ROOT/'deliverable/ROOT_README.md','ROOT_README.md')
files[-1]['path']='README.md'
add(ROOT/'deliverable/README_V3_Archive.md','Exploratiory/v3_fixed_functional_parameters/README.md')
for path in sorted((ROOT/'src').glob('ah_*.py')):add(path,'active_v4/src/'+path.name)
for path in sorted((ROOT/'tests').glob('test_*.py')):add(path,'active_v4/tests/'+path.name)
for name in ['build_notebook.py','execute_notebook_validation.py','validate_completed_resume.py','prepare_v4_publication.py','read_publication_payload.py']:
    add(ROOT/name,'active_v4/'+name)
for path in sorted(validation.rglob('*')):
    if path.is_file():add(path,'validation_v4/'+path.relative_to(validation).as_posix())
for path in sorted(run.rglob('*')):
    if path.is_file() and not path.is_symlink() and path.suffix not in {'.pyc','.zip','.tmp'} and '__pycache__' not in path.parts:
        add(path,'results_v4/'+run.name+'/'+path.relative_to(run).as_posix())
assert {prefix+'results_v4/'+run.name+'/'+path for path in required_parameter_paths} <= {f['path'] for f in files}
publication={'repository':'SergeiVKalinin/PYBAMM_Optimization','branch':'main','files':files,
             'total_bytes':sum(f['bytes'] for f in files),'run_id':run.name}
(ROOT/'publication_manifest.json').write_text(json.dumps(publication,indent=2)+'\n')
print(json.dumps({'validation':result,'publication_files':len(files),'publication_bytes':publication['total_bytes']},indent=2))
