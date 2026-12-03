"""CSV, TSV and JSON result serialization."""
import csv, json
from pathlib import Path

def export_results(results, path, fmt=None):
    p=Path(path); kind=(fmt or p.suffix.lstrip(".") or "csv").lower()
    rows=list(results)
    if kind == "json":
        normalized=[]
        for row in rows:
            item=dict(row)
            positions=item.get("mismatch_positions_list")
            if positions is None:
                raw=item.get("mismatch_positions","")
                positions=[int(value) for value in raw.replace(";",",").split(",") if value.strip().isdigit()] if isinstance(raw,str) else list(raw)
            item["mismatch_positions"]=list(positions)
            item.pop("mismatch_positions_list",None)
            normalized.append(item)
        p.write_text(json.dumps(normalized,indent=2),encoding="utf8")
    elif kind in ("csv","tsv"):
        fields=["chromosome","start","end","strand","guide","candidate","pam","mismatch_count","mismatch_positions","sequence_similarity","predicted_off_target_score","score_model","engine","experimentally_validated"]
        with p.open("w",newline="",encoding="utf8") as f:
            w=csv.DictWriter(f,fieldnames=fields,delimiter="\t" if kind=="tsv" else ",",extrasaction="ignore"); w.writeheader()
            for row in rows:
                item=dict(row); positions=item.get("mismatch_positions_list",item.get("mismatch_positions",[])); item["mismatch_positions"]=(positions if isinstance(positions,str) else ";".join(map(str,positions))); w.writerow(item)
    else: raise ValueError("format must be csv, tsv, or json")
    return p
