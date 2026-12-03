"""GeneWeaver CLI."""
import argparse, json, sys
from pathlib import Path
from time import perf_counter
from geneweaver.bioinformatics.fasta_parser import iter_fasta
from geneweaver.core.models import ParseStats
from geneweaver.bioinformatics.sequence_chunker import iter_fasta_chunks
from geneweaver.bioinformatics.result_export import export_results
from geneweaver.bioinformatics.pam_detector import validate_pam
from geneweaver.engines.cpu_engine import scan_chunk
from geneweaver.engines.cuda_engine import scan_chunk_cuda
from geneweaver.engines.gpu_manager import discover_gpus
from geneweaver.utils.validation import validate_guide

def do_scan(args, cancel_event=None, progress_callback=None):
    guide=validate_guide(args.guide)
    args.pam=validate_pam(args.pam)
    if not 0 <= args.max_mismatches <= len(guide): raise ValueError("max_mismatches must be between zero and guide length")
    if args.chunk_size < len(guide)+len(args.pam): raise ValueError("chunk_size must fit one guide plus PAM window")
    stats={"chunks":0,"bases":0,"alignment_seconds":0.0,"kernel_seconds":0.0,"transfer_seconds":0.0,"execution_engine":None,"fallback_reason":None,"dask_workers":None,"gpu_assignments":None}
    hits=[]; started=perf_counter()
    parse_stats=ParseStats()
    records=iter_fasta(args.fasta,invalid="mask",stats=parse_stats)
    chunks=iter_fasta_chunks(records,args.chunk_size,len(guide)+len(args.pam))
    if args.engine=="distributed":
        tick=perf_counter()
        from geneweaver.distributed.scheduler import scan_chunks as dask_scan
        assignments={}
        for entry in getattr(args,"gpu_workers",[]):
            try:
                address,device=entry.rsplit("=",1); assignments[address]=int(device)
            except (ValueError,AttributeError) as exc:
                raise ValueError("--gpu-worker must use WORKER_ADDRESS=DEVICE_INDEX") from exc
        hits,dstat=dask_scan(chunks,guide,args.max_mismatches,args.pam,workers=args.workers,gpu_assignments=assignments,scheduler_address=getattr(args,"scheduler_address",None))
        stats["alignment_seconds"]+=perf_counter()-tick; stats["chunks"]=dstat["chunks"]
        stats["bases"]=dstat["bases"]; stats["execution_engine"]=dstat["execution_engine"]
        stats["dask_workers"]=dstat["workers"]; stats["gpu_assignments"]=dstat["gpu_assignments"]
    else:
        for chunk in chunks:
            if cancel_event is not None and cancel_event.is_set():
                stats["cancelled"] = True
                break
            stats["chunks"]+=1; stats["bases"]+=len(chunk.sequence)
            tick=perf_counter()
            if args.engine=="cuda":
                part,dstat=scan_chunk_cuda(chunk,guide,args.max_mismatches,args.pam,args.batch_starts,shared=args.cuda_kernel=="shared")
            else: part,dstat=scan_chunk(chunk,guide,args.max_mismatches,args.pam)
            stats["alignment_seconds"]+=perf_counter()-tick
            stats["kernel_seconds"]+=dstat.get("kernel_seconds",0.0); stats["transfer_seconds"]+=dstat.get("transfer_seconds",0.0)
            stats["execution_engine"]=dstat.get("execution_engine",dstat.get("engine",args.engine))
            stats["fallback_reason"]=dstat.get("fallback_reason") or stats["fallback_reason"]
            hits.extend(part)
            if progress_callback is not None:
                progress_callback(stats["bases"],stats["chunks"],len(hits))
            if args.progress: print(f"\rProcessed {stats['bases']:,} bases in {stats['chunks']} chunks; {len(hits)} candidates",end="",file=sys.stderr,flush=True)
    elapsed=perf_counter()-started
    # remove duplicates from any externally supplied overlapping chunks
    unique={(h["chromosome"],h["start"],h["strand"]):h for h in hits}; hits=list(unique.values())
    hits.sort(key=lambda h:(-h["predicted_off_target_score"],h["chromosome"],h["start"],h["strand"]))
    export_results(hits,args.output)
    report={"input":str(args.fasta),"guide":guide,"pam":args.pam,"max_mismatches":args.max_mismatches,"requested_engine":args.engine,"cuda_kernel":args.cuda_kernel if args.engine=="cuda" else None,"execution_engine":stats["execution_engine"] or "cpu","fallback_reason":stats["fallback_reason"],"cuda":discover_gpus(),"dask_workers":stats["dask_workers"],"gpu_assignments":stats["gpu_assignments"],"fasta_record_count":parse_stats.record_count,"fasta_bases":parse_stats.total_bases,"chunks":stats["chunks"],"bases_in_chunks_including_overlap":stats["bases"],"candidate_count":len(hits),"elapsed_seconds":elapsed,"alignment_seconds":stats["alignment_seconds"],"kernel_seconds":stats["kernel_seconds"],"transfer_seconds":stats["transfer_seconds"],"cancelled":stats.get("cancelled",False),"coordinate_convention":"zero-based, half-open","results_are_experimental":False,"output":str(args.output)}
    if args.report: Path(args.report).write_text(json.dumps(report,indent=2),encoding="utf8")
    print("\n" if args.progress else "",end="")
    print(json.dumps(report,indent=2))
    return report

def build_parser():
    parser=argparse.ArgumentParser(prog="geneweaver",description="PAM-aware CRISPR candidate site scanner")
    sub=parser.add_subparsers(dest="command",required=True)
    scan=sub.add_parser("scan",help="scan FASTA records for candidate sites")
    scan.add_argument("--fasta",required=True,type=Path); scan.add_argument("--guide",required=True); scan.add_argument("--pam",default="NGG"); scan.add_argument("--max-mismatches",type=int,default=4)
    scan.add_argument("--engine",choices=["cpu","cuda","distributed"],default="cpu"); scan.add_argument("--cuda-kernel",choices=["baseline","shared"],default="baseline"); scan.add_argument("--chunk-size",type=int,default=1_000_000); scan.add_argument("--batch-starts",type=int,default=65_536); scan.add_argument("--workers",type=int); scan.add_argument("--output",type=Path,default=Path("geneweaver_results.csv")); scan.add_argument("--report",type=Path); scan.add_argument("--progress",action="store_true")
    scan.add_argument("--gpu-worker",dest="gpu_workers",action="append",default=[],metavar="WORKER=DEVICE",help="Explicit Dask worker-address to CUDA device-index assignment; requires an active Dask cluster")
    scan.add_argument("--scheduler-address",help="Connect distributed mode to an existing Dask scheduler")
    bench=sub.add_parser("benchmark",help="run measured CPU benchmark on synthetic deterministic input"); bench.add_argument("--length",type=int,default=100_000); bench.add_argument("--output",default="data/benchmarks/latest")
    sub.add_parser("dashboard",help="launch optional Textual dashboard")
    sub.add_parser("gpu-info",help="inspect CUDA device availability")
    return parser

def main(argv=None):
    parser=build_parser(); args=parser.parse_args(argv)
    try:
        if args.command=="scan": do_scan(args)
        elif args.command=="dashboard":
            from geneweaver.dashboard.app import run_dashboard
            run_dashboard()
        elif args.command=="gpu-info": print(json.dumps(discover_gpus(),indent=2))
        elif args.command=="benchmark":
            import random
            from geneweaver.benchmarking.benchmark import run_benchmark
            sequence="".join(random.Random(23).choices("ACGT",k=args.length))
            rows,paths=run_benchmark(sequence,"ACGTACGTACGTACGTACGT",output=args.output)
            print(json.dumps({"measurements":rows,"reports":[str(p) for p in paths]},indent=2))
    except (ValueError,FileNotFoundError,RuntimeError) as exc:
        parser.exit(2,f"geneweaver: error: {exc}\n")

if __name__=="__main__": main()
