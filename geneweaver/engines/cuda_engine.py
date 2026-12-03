"""Optional Numba CUDA Hamming kernels (baseline and shared guide)."""
from __future__ import annotations
try:
    from numba import cuda, uint8, int16, uint32, uint64
    CUDA_IMPORT_ERROR = None
except Exception as exc:  # optional dependency
    cuda = None
    CUDA_IMPORT_ERROR = str(exc)

if cuda is not None:
    @cuda.jit
    def alignment_kernel(sequence, guide, starts, guide_len, mismatch_limit, counts, masks):
        tid = cuda.grid(1)
        if tid >= starts.size: return
        start = starts[tid]; count = 0; mask = uint64(0)
        for pos in range(guide_len):
            if sequence[start+pos] != guide[pos]:
                count += 1
                mask |= 1 << pos
        counts[tid] = count if count <= mismatch_limit else -1
        masks[tid] = mask if count <= mismatch_limit else 0

    @cuda.jit
    def alignment_shared_kernel(sequence, guide, starts, guide_len, mismatch_limit, counts, masks):
        shared_guide = cuda.shared.array(shape=64, dtype=uint8)
        tid = cuda.threadIdx.x
        for pos in range(tid, guide_len, cuda.blockDim.x):
            shared_guide[pos] = guide[pos]
        cuda.syncthreads()
        gid = cuda.grid(1)
        if gid >= starts.size: return
        start = starts[gid]; count = 0; mask = uint64(0)
        for pos in range(guide_len):
            if sequence[start+pos] != shared_guide[pos]:
                count += 1; mask |= 1 << pos
        counts[gid] = count if count <= mismatch_limit else -1
        masks[gid] = mask if count <= mismatch_limit else 0

def cuda_available():
    try: return cuda is not None and cuda.is_available()
    except Exception: return False

def scan_chunk_cuda(chunk, guide: str | bytes, max_mismatches=4, pam="NGG", batch_starts=65536, *, shared=False):
    """Run GPU Hamming comparisons for PAM-qualified windows; CPU fallback is explicit in engine label."""
    if batch_starts < 1:
        raise ValueError("batch_starts must be positive")
    if not cuda_available():
        from geneweaver.engines.cpu_engine import scan_chunk
        hits, stats = scan_chunk(chunk, guide, max_mismatches, pam)
        stats["fallback_reason"] = CUDA_IMPORT_ERROR or "No CUDA device detected"
        stats["execution_engine"] = "cpu-fallback"
        return hits, stats
    import numpy as np
    from geneweaver.bioinformatics.alignment import reverse_complement
    from geneweaver.bioinformatics.pam_detector import pam_matches, validate_pam
    from geneweaver.bioinformatics.off_target_scorer import HeuristicScorer
    text = guide.decode() if isinstance(guide, bytes) else guide
    if not text or any(base not in "ACGT" for base in text): raise ValueError("Guide must contain only A/C/G/T bases")
    if len(text)>64: raise ValueError("CUDA kernels support guide lengths up to 64 bases")
    if not 0 <= max_mismatches <= len(text): raise ValueError("Invalid mismatch limit")
    pam=validate_pam(pam)
    raw = chunk.sequence.upper().encode("ascii") if isinstance(chunk.sequence,str) else chunk.sequence.upper()
    width = len(text)+len(pam); owned = min(chunk.valid_starts, max(0,len(raw)-width+1))
    output=[]; transfer=kernel=0.0
    for strand in ("+", "-"):
        oriented = raw if strand == "+" else reverse_complement(raw)
        total = max(0,len(oriented)-width+1)
        seq=np.frombuffer(oriented,dtype=np.uint8); gd=np.frombuffer(text.encode(),dtype=np.uint8)
        import time
        tick=time.perf_counter(); ds=cuda.to_device(seq); dg=cuda.to_device(gd); transfer += time.perf_counter()-tick
        for offset in range(0,owned,batch_starts):
            stop=min(offset+batch_starts,owned)
            starts=np.arange(offset,stop,dtype=np.int32) if strand=="+" else np.arange(total-1-offset,total-1-stop,-1,dtype=np.int32)
            tick=time.perf_counter(); di=cuda.to_device(starts)
            dc=cuda.device_array(len(starts),dtype=np.int16); dm=cuda.device_array(len(starts),dtype=np.uint64); transfer += time.perf_counter()-tick
            threads=128; blocks=(len(starts)+threads-1)//threads; kernel_fn=alignment_shared_kernel if shared else alignment_kernel
            tick=time.perf_counter(); kernel_fn[blocks,threads](ds,dg,di,len(text),max_mismatches,dc,dm); cuda.synchronize(); kernel += time.perf_counter()-tick
            tick=time.perf_counter(); counts=dc.copy_to_host(); masks=dm.copy_to_host(); transfer += time.perf_counter()-tick
            for j,start in enumerate(starts):
                index=int(start); p=oriented[index+len(text):index+width]
                if not pam_matches(p,pam) or counts[j] < 0: continue
                target=oriented[index:index+len(text)].decode(); positions=tuple(k+1 for k in range(len(text)) if int(masks[j]) & (1<<k))
                genomic=chunk.start_position + (index if strand=="+" else total-1-index); score=HeuristicScorer().score(positions)
                legacy=max(0.0,min(100.0,100-len(positions)*12-sum(x>=11 for x in positions)*5))
                output.append({"chromosome":chunk.chromosome,"start":genomic,"end":genomic+width,"strand":strand,"guide":text,"candidate":target,"pam":p.decode(),"mismatch_count":len(positions),"mismatch_positions":",".join(map(str,positions)),"mismatch_positions_list":list(positions),"sequence_similarity":1-len(positions)/len(text),"predicted_off_target_score":score,"score_model":"GeneWeaver heuristic v1 (not CFD)","engine":"cuda-shared" if shared else "cuda","experimentally_validated":False,"chunk_index":chunk.chunk_index,"start_position":genomic,"end_position":genomic+width-1,"target":target,"seed_mismatches":sum(x>=11 for x in positions),"gc_content":round((target.count("G")+target.count("C"))/len(target)*100,2),"candidate_score":round(legacy,2),"priority":"High" if legacy>=80 else "Medium" if legacy>=55 else "Low"})
    return output,{"candidates":len(output),"kernel_seconds":kernel,"transfer_seconds":transfer,"windows_scanned":owned*2}
