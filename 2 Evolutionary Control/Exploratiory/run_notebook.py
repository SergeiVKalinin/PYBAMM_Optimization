"""Execute the self-contained notebook and preserve all generated cell outputs.

Usage: python run_notebook.py --profile LIGHT
Dependencies: pip install nbclient nbformat ipykernel
The notebook itself installs its simulation requirements when missing.
"""
import argparse
import sys
import traceback
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from traitlets.config import Config

parser=argparse.ArgumentParser()
parser.add_argument("--profile",choices=["LIGHT","FULL"],default="LIGHT")
parser.add_argument("--notebook",default=str(Path(__file__).with_name("Evolutionary_Grammar_Search.ipynb")))
parser.add_argument("--output",default=None)
parser.add_argument("--transport",choices=["tcp","ipc"],default="tcp",help="IPC is useful in restricted Unix runtimes.")
parser.add_argument("--engine",choices=["nbclient","ipython"],default="nbclient",
                    help="The fresh-process IPython engine also works where local kernel sockets are unavailable.")
args=parser.parse_args()
source=Path(args.notebook).resolve()
output=Path(args.output).resolve() if args.output else source.with_name(source.stem+"_executed_"+args.profile.lower()+".ipynb")
nb=nbformat.read(source,as_version=4)
for cell in nb.cells:
    if cell.cell_type=="code" and '# EDIT THESE SETTINGS BEFORE RUN ALL.' in cell.source:
        cell.source=cell.source.replace('RUN_PROFILE = "LIGHT"',f'RUN_PROFILE = "{args.profile}"')
try:
    if args.engine == "nbclient":
        client=NotebookClient(nb,timeout=3600,kernel_name="python3",resources={"metadata":{"path":str(source.parent)}},record_timing=True,
                              config=Config({"KernelManager":{"transport":args.transport}}))
        client.execute()
    else:
        import os
        from IPython.core.interactiveshell import InteractiveShell
        from IPython.utils.capture import capture_output
        os.chdir(source.parent)
        shell=InteractiveShell.instance()
        nb.metadata["execution_engine"]="Fresh-process IPython InteractiveShell; no previous user namespace or stored data."
        count=0
        for index,cell in enumerate(nb.cells):
            if cell.cell_type!="code": continue
            count+=1
            print(f"Executing code cell {count} (notebook cell {index+1})",flush=True)
            with capture_output(stdout=True,stderr=True,display=True) as captured:
                result=shell.run_cell(cell.source,store_history=False)
            cell.execution_count=count
            cell.outputs=[]
            for stream in ("stdout","stderr"):
                text=getattr(captured,stream)
                if text:
                    cell.outputs.append(nbformat.v4.new_output("stream",name=stream,text=text))
                    print(text,end="",file=sys.stdout if stream=="stdout" else sys.stderr,flush=True)
            for rich in captured.outputs:
                cell.outputs.append(nbformat.v4.new_output("display_data",data=rich.data,metadata=rich.metadata))
            failure=result.error_before_exec or result.error_in_exec
            if failure is not None:
                cell.outputs.append(nbformat.v4.new_output("error",ename=type(failure).__name__,evalue=str(failure),
                                        traceback=traceback.format_exception(type(failure),failure,failure.__traceback__)))
                raise failure
finally:
    nbformat.write(nb,output)
    print("Executed notebook saved:",output,flush=True)
