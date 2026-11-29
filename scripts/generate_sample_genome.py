"""Generate reproducible synthetic FASTA with known SpCas9 sites."""
import argparse, random
from pathlib import Path

def generate(length=5000, records=2, seed=17, output="data/sample/sample_genome.fasta", guide="ATCGGCTAACGTAGCTACGA"):
    rng=random.Random(seed); p=Path(output); p.parent.mkdir(parents=True,exist_ok=True)
    seqs=[list(rng.choices("ACGT",k=length)) for _ in range(records)]
    # Embed exact and controlled one-mismatch plus PAM examples in record 1.
    if length >= len(guide)+3 and records:
        for offset, target in ((25,guide),(80,guide[:8]+("A" if guide[8]!="A" else "C")+guide[9:])):
            if offset+len(target)+3 <= length:
                seqs[0][offset:offset+len(target)]=target
                seqs[0][offset+len(target):offset+len(target)+3]="AGG"
    with p.open("w",encoding="ascii",newline="\n") as f:
        for i,seq in enumerate(seqs):
            f.write(f">synthetic_chr{i+1} generated seed={seed}; synthetic data\n")
            text="".join(seq)
            for j in range(0,len(text),80): f.write(text[j:j+80]+"\n")
    return p

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--length",type=int,default=5000); ap.add_argument("--records",type=int,default=2); ap.add_argument("--seed",type=int,default=17); ap.add_argument("--output",default="data/sample/sample_genome.fasta"); ap.add_argument("--guide",default="ATCGGCTAACGTAGCTACGA"); a=ap.parse_args()
    print(generate(a.length,a.records,a.seed,a.output,a.guide))
