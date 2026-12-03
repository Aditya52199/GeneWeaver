"""Write machine-readable and Markdown benchmark reports."""
import csv, json
from pathlib import Path

def write_report(rows, output_prefix):
    prefix=Path(output_prefix); prefix.parent.mkdir(parents=True,exist_ok=True)
    csv_path=prefix.with_suffix(".csv"); md_path=prefix.with_suffix(".md")
    keys=list(rows[0]) if rows else ["engine","seconds","items"]
    with csv_path.open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
    with md_path.open("w",encoding="utf8") as f:
        f.write("# GeneWeaver benchmark\n\nMeasurements from this run; CUDA values are omitted when unavailable.\n\n")
        if rows:
            f.write("| " + " | ".join(keys) + " |\n")
            f.write("|"+"|".join(["---"]*len(keys))+"|\n")
            for row in rows: f.write("| " + " | ".join(str(row.get(k,"")) for k in keys) + " |\n")
    return csv_path,md_path
