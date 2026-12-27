"""Run from this directory, in a clean Python process per fold."""
import os,sys
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','JULIA_NUM_THREADS']:
    os.environ[key]='1'
import argparse
from pathlib import Path
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['study','full','light'],default='study')
    p.add_argument('--fold',type=int,choices=[0,1,2],default=0)
    p.add_argument('--folder',default='results')
    p.add_argument('--stage',choices=['1','2','both'],default='both')
    args=p.parse_args()
    from evolution import stage1,stage2
    if args.stage in ('1','both'):stage1(args.fold,args.mode,args.folder)
    if args.stage in ('2','both'):stage2(args.fold,args.mode,args.folder)
if __name__=='__main__':
    main()
