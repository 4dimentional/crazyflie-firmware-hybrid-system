#!/usr/bin/env python3
"""Reproduce extraction, firmware comparison and semantic/metamorphic tests."""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from build import ROOT, GENERATED
from verify import Suite

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--random-ticks',type=int,default=2000)
    args=p.parse_args()
    if args.random_ticks < 1:p.error('--random-ticks must be positive')
    start=time.monotonic()
    GENERATED.mkdir(parents=True,exist_ok=True)
    report_file=GENERATED/'verification.json'
    report_file.write_text(json.dumps({'result':'RUNNING'})+'\n')
    try:
        report=Suite(GENERATED).run(args.random_ticks)
    except Exception as error:
        report_file.write_text(json.dumps({'result':'FAIL','stage':'firmware_comparison',
                                          'error':str(error)},indent=2)+'\n')
        raise
    report['firmware_comparison_result']=report['result']
    report['result']='RUNNING'
    report_file.write_text(json.dumps(report,indent=2)+'\n')
    command=[sys.executable,'-m','pytest',str(ROOT/'test_semantics.py'),'-q']
    result=subprocess.run(command,capture_output=True,text=True)
    log=result.stdout+result.stderr
    (GENERATED/'semantic_tests.txt').write_text(log)
    print(log,end='')
    report['semantic_tests']={'command':command,'exit_code':result.returncode,'output':log.strip()}
    report['implementation_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in ROOT.glob('*.py')}
    report['elapsed_seconds']=round(time.monotonic()-start,3)
    report['result']='PASS' if result.returncode==0 else 'FAIL'
    report_file.write_text(json.dumps(report,indent=2)+'\n')
    if result.returncode:raise SystemExit(result.returncode)
    print(f"PASS: {report['ticks']} firmware ticks, {len(report['cases'])} scenarios; "
          f"all {report['memory_bytes']} bytes/tick equal. Report: {GENERATED/'verification.json'}")

if __name__=='__main__':main()
