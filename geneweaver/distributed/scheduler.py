"""Dask task scheduling; CPU distributed mode works without GPU assumptions."""
def scan_chunks(chunks, guide, max_mismatches=4, pam="NGG", workers=None, retries=1, gpu_assignments=None, scheduler_address=None):
    try:
        from dask.distributed import Client, LocalCluster, get_client
    except ImportError as exc:
        raise RuntimeError("Distributed mode requires the optional 'distributed' package") from exc
    from geneweaver.distributed.workers import scan_worker
    owned = False
    try:
        if scheduler_address:
            client=Client(scheduler_address)
            owned=True
        else:
            client = get_client()
    except ValueError:
        cluster = LocalCluster(n_workers=workers or 2, threads_per_worker=1, processes=True)
        client = Client(cluster); owned = True
    try:
        assignments=dict(gpu_assignments or {})
        worker_info=client.scheduler_info()["workers"]
        worker_addresses=set(worker_info)
        if assignments:
            unknown=set(assignments)-worker_addresses
            if unknown: raise ValueError(f"GPU assignment contains unknown worker address(es): {sorted(unknown)}")
            devices=list(assignments.values())
            if any(not isinstance(device,int) or device<0 for device in devices): raise ValueError("GPU device assignments must be nonnegative integer indices")
            slots=[(worker_info[address].get("host",address),device) for address,device in assignments.items()]
            if len(set(slots))!=len(slots): raise ValueError("Assign each GPU on a host to at most one Dask worker")
            unreserved=[address for address in assignments if worker_info[address].get("resources",{}).get("GPU",0)<1]
            if unreserved: raise ValueError(f"Assigned Dask workers must advertise the GPU=1 resource: {unreserved}")
        hits=[]; results=[]; pending=[]; bases=0; assignment_items=list(assignments.items()); next_assignment=0
        for chunk in chunks:
            bases += len(chunk.sequence)
            if assignment_items:
                address,device_id=assignment_items[next_assignment%len(assignment_items)]; next_assignment+=1
                future=client.submit(scan_worker,chunk,guide,max_mismatches,pam,device_id,retries=retries,pure=False,workers=[address],allow_other_workers=False,resources={"GPU":1})
            else:
                future=client.submit(scan_worker,chunk,guide,max_mismatches,pam,retries=retries,pure=False)
            pending.append(future)
            if len(pending)>=8:
                batch=client.gather(pending); results.extend(batch); hits.extend(hit for part,_ in batch for hit in part); pending.clear()
        if pending:
            batch=client.gather(pending); results.extend(batch); hits.extend(hit for part,_ in batch for hit in part)
        # Chunk ownership avoids overlap duplication; this guard also protects retries/input overlap.
        unique = {(h["chromosome"], h["start"], h["strand"]): h for h in hits}
        execution="dask-cuda" if assignments else "dask-cpu"
        return list(unique.values()), {"chunks":len(results),"bases":bases,"candidates":len(unique),"workers":len(client.scheduler_info()["workers"]),"engine":execution,"execution_engine":execution,"gpu_assignments":assignments}
    finally:
        if owned: client.close()
