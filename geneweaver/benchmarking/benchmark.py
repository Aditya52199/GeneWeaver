"""Run equal-workload CPU/CUDA benchmark using observed timings."""
from time import perf_counter
from geneweaver.engines.cpu_engine import scan_sequence
from geneweaver.engines.gpu_manager import discover_gpus
from geneweaver.benchmarking.report import write_report

def run_benchmark(sequence, guide, max_mismatches=4, pam="NGG", output="data/benchmarks/latest"):
    cpu_start=perf_counter(); cpu_hits,_=scan_sequence(sequence,"synthetic",guide,max_mismatches,pam); cpu_time=perf_counter()-cpu_start
    width=len(guide)+len(pam); comparisons=max(0,len(sequence)-width+1)*2
    rows=[{"engine":"cpu","input_bases":len(sequence),"comparisons":comparisons,"seconds":cpu_time,"throughput_comparisons_per_second":comparisons/cpu_time if cpu_time else None,"candidates":len(cpu_hits),"speedup":1.0,"available":True,"note":"Measured on current host"}]
    gpu=discover_gpus()
    if gpu["available"]:
        from geneweaver.core.models import GenomicChunk
        from geneweaver.engines.cuda_engine import scan_chunk_cuda
        raw=sequence.encode("ascii") if isinstance(sequence,str) else sequence
        chunk=GenomicChunk("synthetic",0,raw,max(0,len(raw)-width+1),0)
        reference={(h["chromosome"],h["start"],h["strand"],h["candidate"],h["pam"],h["mismatch_positions"]) for h in cpu_hits}
        for name,shared in (("cuda-baseline",False),("cuda-shared",True)):
            started=perf_counter(); hits,metrics=scan_chunk_cuda(chunk,guide,max_mismatches,pam,shared=shared); elapsed=perf_counter()-started
            observed={(h["chromosome"],h["start"],h["strand"],h["candidate"],h["pam"],h["mismatch_positions"]) for h in hits}
            if observed != reference: raise RuntimeError(f"{name} output did not match CPU reference")
            rows.append({"engine":name,"input_bases":len(sequence),"comparisons":comparisons,"seconds":elapsed,"throughput_comparisons_per_second":comparisons/elapsed if elapsed else None,"candidates":len(hits),"speedup":cpu_time/elapsed if elapsed else None,"available":True,"note":f"kernel={metrics['kernel_seconds']:.6f}s; transfers={metrics['transfer_seconds']:.6f}s; verified against CPU"})
    else: rows.append({"engine":"cuda","input_bases":len(sequence),"comparisons":comparisons,"seconds":None,"throughput_comparisons_per_second":None,"candidates":None,"speedup":None,"available":False,"note":gpu["reason"]})
    paths=write_report(rows,output)
    return rows,paths
