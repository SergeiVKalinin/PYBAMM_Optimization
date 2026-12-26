"""Immutable campaign-level recovery bundles for V4.

Each anchor group or completed campaign is one transaction. Only new ledger
bytes, new traces and the final campaign checkpoint are compressed and pushed.
The manifest is the commit index. Recovery starts the first uncommitted campaign
from scratch (never pretends to resume within a generation).
"""
from __future__ import annotations
import copy, hashlib, json, os, re, shutil, tempfile, zipfile
from pathlib import Path
from datetime import datetime, timezone
from reporting import save_json, file_digest, json_safe
from github_export import publish_results, github_token, _settings, _validate_settings, _git, GitHubExportError

LEDGERS=("evaluations.jsonl","protocols.jsonl","proposals.jsonl","generations.jsonl")
STATIC=("config.json","environment.json","source_hashes.json","budget.json","calibration.json",
        "mechanisms.json","physics_validation.json","algebra_validation.json","synthetic_validation.json",
        "initialization_validation.json")
PART_LIMIT=40*1024*1024

def now():
    return datetime.now(timezone.utc).isoformat()

def read_manifest(root):
    return json.loads((Path(root)/"manifest.json").read_text())

def _index_update(root, manifest, status, **extra):
    manifest={**manifest,**json_safe(extra),"status":status,"updated_utc":now()}
    save_json(Path(root)/"manifest.json",manifest)
    return manifest

def offsets(root):
    root=Path(root)
    return {n:(root/n).stat().st_size if (root/n).exists() else 0 for n in LEDGERS}

def _static(root):
    root=Path(root)
    files=[n for n in STATIC if (root/n).is_file()]
    files += [p.relative_to(root).as_posix() for p in sorted((root/"source_code").glob("*.py"))]
    return files

def begin(root,cfg,resuming=False):
    root=Path(root); m=read_manifest(root)
    if not resuming:
        m.update(durable_units=[],completed_campaigns=0,actual_candidate_simulator_calls=0,
                 proposal_records=0,storage_format="v4_immutable_campaign_bundles")
        m=_index_update(root,m,"started")
        receipt=publish_results(root,cfg,stage="started",include_paths=_static(root))
        print("GitHub preflight:",receipt.get("status"),flush=True)
    else:
        # Remote verified checkpoint is the authority. Do not publish a fresh
        # started manifest and do not erase its completed-unit index.
        m=_index_update(root,m,"running",resumed_utc=now())
    return m

def _bundle_parts(root,rel,cfg):
    # Matches the native exporter exactly (large files split into adjacent parts).
    size=(Path(root)/rel).stat().st_size
    limit=int(float(_settings(cfg)["max_blob_mib"])*1024*1024)
    if size<=limit: return [rel]
    return [rel+f".part{i:04d}" for i in range((size+limit-1)//limit)]

def commit_unit(root,cfg,journal,unit,mark,record_start,proposal_start,kind,seed,
                family=None,method=None,summary=None):
    root=Path(root); m=read_manifest(root)
    if any(u["id"]==unit for u in m["durable_units"]):
        raise RuntimeError("Duplicate committed unit "+unit)
    folder=root/"_checkpoints"; folder.mkdir(exist_ok=True)
    rel=f"_checkpoints/{unit}.bundle"; path=root/rel
    new_records=journal.records[record_start:]
    traces=[r["trace_path"] for r in new_records if r.get("trace_path")]
    with zipfile.ZipFile(path.with_suffix(".tmp"),"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
        for n in LEDGERS:
            p=root/n
            if p.exists() and p.stat().st_size>mark[n]:
                with p.open("rb") as src,z.open(n,"w",force_zip64=True) as dst:
                    src.seek(mark[n]); shutil.copyfileobj(src,dst,length=1024*1024)
        for n in traces: z.write(root/n,n)
        if kind=="campaign":
            checkpoint=f"checkpoint/{family}_{method}_{seed}.json"
            if (root/checkpoint).exists(): z.write(root/checkpoint,checkpoint)
    os.replace(path.with_suffix(".tmp"),path)
    entry=dict(id=unit,kind=kind,seed=int(seed),grammar=family,method=method,path=rel,
               parts=_bundle_parts(root,rel,cfg),bytes=path.stat().st_size,sha256=file_digest(path),
               evaluations=len(new_records),proposals=len(journal.proposals)-proposal_start,
               summary=json_safe(summary) if summary is not None else None)
    m["durable_units"].append(entry)
    m=_index_update(root,m,"running",completed_campaigns=sum(u["kind"]=="campaign" for u in m["durable_units"]),
                    actual_candidate_simulator_calls=len(journal.records),proposal_records=len(journal.proposals))
    receipt=flush_pending(root,cfg)
    print(f"Durable unit {unit}: {receipt.get('status')} · {entry['bytes']/2**20:.1f} MiB; "
          f"campaigns {m['completed_campaigns']}",flush=True)
    return entry

def _published_ids(root):
    p=Path(root)/"publication_progress.json"
    return set(json.loads(p.read_text()).get("published_ids",[])) if p.exists() else set()

def flush_pending(root,cfg):
    """Publish each outstanding immutable bundle with precisely its index prefix."""
    root=Path(root); full=read_manifest(root)
    if cfg["github"].get("mode")=="off":
        return {"status":"disabled","local_results":str(root)}
    known=_published_ids(root); receipt={"status":"published","local_results":str(root)}
    try:
        for i,u in enumerate(full.get("durable_units",[])):
            if u["id"] in known: continue
            prefix=full["durable_units"][:i+1]
            delta={**full,"durable_units":prefix,
                   "completed_campaigns":sum(x["kind"]=="campaign" for x in prefix),
                   "actual_candidate_simulator_calls":sum(x["evaluations"] for x in prefix),
                   "proposal_records":sum(x["proposals"] for x in prefix)}
            _index_update(root,delta,"running")
            receipt=publish_results(root,cfg,stage="checkpoint",include_paths=_static(root)+[u["path"]])
            if receipt.get("status")!="published": return receipt
            known.add(u["id"])
            save_json(root/"publication_progress.json",{"published_ids":[x["id"] for x in prefix],"receipt":receipt})
        return receipt
    finally:
        save_json(root/"manifest.json",full)


def _read_remote(work,token,head,destination,rel):
    if rel.startswith("/") or ".." in Path(rel).parts: raise ValueError("Unsafe checkpoint path")
    result=_git(work,token,"show",head+":"+destination+"/"+rel,check=False)
    if result.returncode: raise GitHubExportError("Cannot retrieve checkpoint file: "+rel)
    return result.stdout

def restore_from_github(root,cfg,source_dir):
    """Recover only manifest-committed units into a fresh local run directory."""
    root=Path(root); settings=_settings(cfg); repo,branch,destination=_validate_settings(settings,root)
    token=github_token()
    if not token: raise GitHubExportError("GITHUB_TOKEN is required to restore a run")
    if any((root/n).exists() for n in (*LEDGERS,"manifest.json")):
        raise ValueError("Resume requires a fresh local runtime/directory; keep existing local files separately.")
    root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pybamm_resume_") as td:
        work=Path(td);(work/"repo").mkdir()
        helper=work/"askpass.sh";helper.write_text('#!/bin/sh\ncase "$1" in\n *Username*) printf "%s\\n" x-access-token ;;\n *) printf "%s\\n" "$GITHUB_TOKEN" ;;\nesac\n');helper.chmod(0o700)
        _git(work,token,"init","-q")
        _git(work,token,"remote","add","origin","https://github.com/"+repo+".git")
        _git(work,token,"fetch","--quiet","--no-tags","--depth=1","--filter=blob:none","origin","refs/heads/"+branch)
        head=_git(work,token,"rev-parse","FETCH_HEAD").stdout.decode().strip()
        get=lambda n:_read_remote(work,token,head,destination,n)
        manifest=json.loads(get("manifest.json"))
        if manifest.get("storage_format")!="v4_immutable_campaign_bundles": raise ValueError("Not a V4 recoverable run")
        if manifest.get("status")=="completed": raise ValueError("Run already completed on GitHub; start a new run instead")
        saved=json.loads(get("config.json"))
        if saved!=json_safe(cfg): raise ValueError("Resume settings differ from saved config.json; match profile, seeds, initialization and other settings exactly.")
        hashes=json.loads(get("source_hashes.json"))
        if hashes!={p.name:file_digest(p) for p in sorted(Path(source_dir).glob("*.py"))}:
            raise ValueError("Source revision differs from checkpoint; use the exact original V4 notebook revision")
        for n in (*STATIC,):
            if n in ("config.json","source_hashes.json","environment.json"):
                (root/n).write_bytes(get(n))
            elif n not in ("algebra_validation.json","synthetic_validation.json","initialization_validation.json"):
                try: (root/n).write_bytes(get(n))
                except GitHubExportError: pass
        for u in manifest.get("durable_units",[]):
            path=root/u["path"];path.parent.mkdir(parents=True,exist_ok=True)
            with path.open("wb") as f:
                for part in u["parts"]: f.write(get(part))
            if path.stat().st_size!=u["bytes"] or file_digest(path)!=u["sha256"]:
                raise GitHubExportError("Checksum mismatch: "+u["id"])
            with zipfile.ZipFile(path) as z:
                for name in z.namelist():
                    if name.startswith("/") or ".." in Path(name).parts or not (name in LEDGERS or name.startswith(("traces/","checkpoint/"))):
                        raise ValueError("Unsafe recovery archive member")
                    target=root/name;target.parent.mkdir(parents=True,exist_ok=True)
                    with z.open(name) as src,target.open("ab" if name in LEDGERS else "wb") as dst: shutil.copyfileobj(src,dst)
            print("Restored",u["id"],flush=True)
    save_json(root/"manifest.json",manifest)
    save_json(root/"publication_progress.json",{"published_ids":[u["id"] for u in manifest["durable_units"]]})
    print("Restored",manifest.get("completed_campaigns",0),"complete campaigns; uncommitted work will restart.",flush=True)
    return manifest

def publish_completed(root,cfg):
    """Publish final derived outputs in bounded delta commits. Raw traces and
    proposal JSONL are already in verified campaign bundles. The complete
    consolidated raw archive remains local; no cumulative Git snapshot."""
    root=Path(root); final=read_manifest(root)
    if final.get("status")!="completed": raise ValueError("Complete the scientific run before final publication")
    if cfg["github"].get("mode")=="off":
        return {"status":"disabled","local_results":str(root)}
    pending=flush_pending(root,cfg)
    if pending.get("status")!="published": return pending
    # V4 archives all raw data in bundles. Keep convenient consolidated
    # evaluation and generation ledgers, reports and all scientific figures.
    omit={"manifest.json","publication_receipt.json","publication_progress.json",
          "proposals.jsonl","proposals.csv"}
    files=[]
    for p in sorted(root.rglob("*")):
        r=p.relative_to(root)
        if not p.is_file() or p.is_symlink() or r.parts[0] in {"_checkpoints","traces","checkpoint","source_code","__pycache__"} or p.name in omit or p.suffix in {".zip",".tmp",".pyc"}:
            continue
        files.append(r.as_posix())
    # Batch by uncompressed file bytes to avoid the previous multi-GB push.
    batches=[]; current=[]; count=0; limit=100*1024*1024
    for name in files:
        n=(root/name).stat().st_size
        if current and count+n>limit: batches.append(current);current=[];count=0
        current.append(name);count+=n
    if current: batches.append(current)
    final["remote_storage"]={"raw_data":"Reconstruct exact ledgers/traces from ordered durable_units bundles; each bundle is ZIP-format, SHA256 verified.",
                             "local_only_duplicates":["proposals.jsonl","proposals.csv"],"published_derived_files":files,
                             "large_file_note":"Oversized files use adjacent .parts.json reconstruction metadata.",
                             "final_report_batches":len(batches)}
    try:
        _index_update(root,final,"publishing")
        for i,b in enumerate(batches):
            receipt=publish_results(root,cfg,stage="checkpoint",include_paths=b)
            if receipt.get("status")!="published": return receipt
            print(f"Verified final report batch {i+1}/{len(batches)}",flush=True)
        save_json(root/"manifest.json",final)
        return publish_results(root,cfg,stage="completed",include_paths=[])
    finally:
        # Local scientific completion survives publishing failure.
        save_json(root/"manifest.json",final)
