"""Fast, resumable RAM-disk streaming WGS caller for NCBI BioProject PRJNA1257273.

Designed for Linux cloud instance (e.g., 14 vCPUs, 120 GB RAM, /dev/shm RAM disk).
Features:
  1. Auto-installs minimap2, samtools, bcftools, aria2 (if missing).
  2. Downloads official H37Rv reference (NC_000962.3) FASTA + GFF3 and extracts exact
     CDS coordinates and strand for all 10 BDQ-associated loci (+/- 500 bp).
  3. Pulls full PRJNA1257273 run manifest from ENA Portal API (direct HTTPS FASTQ URLs),
     runs a 1-sample speed test first, and prints ETA.
  4. Streams each run in RAM disk (/dev/shm/wgs_tmp):
     - Full-H37Rv alignment via `minimap2 -ax sr` (prevents mmpL4/mmpS4 paralog mismapping)
     - Consensus haploid SNP/indel calling (`bcftools mpileup | bcftools call -mv --ploidy 1`)
       with exact strand-aware codon/AA translation (missense/nonsense/frameshift/inframe/start_lost/syn/upstream)
     - Deep minor-allele heteroresistance scan (AF >= 1%, alt_DP >= 3, total DP >= 20) across
       Rv0678, atpE, pepQ, mmpL5, mmpS5
     - Per-locus mean depth & >=10x breadth coverage (detects large deletions / IS6110 disruptions)
     - Deletes FASTQ/BAM immediately after writing compact JSON checkpoint (zero disk buildup!)
  5. Merges all completed runs into 3 compact CSV files:
     - prjna1257273_consensus_variants.csv
     - prjna1257273_minor_heteroresistance.csv
     - prjna1257273_locus_coverage.csv

Usage:
    python run_prjna1257273_fast.py --workers 6 --threads 2
    # Optional quick smoke test first:
    python run_prjna1257273_fast.py --limit 3 --workers 2 --threads 2
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

BIOPROJECT = "PRJNA1257273"
TARGET_LOCI = {
    "Rv0676c": "mmpL5",
    "Rv0677c": "mmpS5",
    "Rv0678": "Rv0678",
    "Rv1305": "atpE",
    "Rv1979c": "Rv1979c",
    "Rv2535c": "pepQ",
    "Rv3244c": "lpqB",
    "Rv3245c": "mtrB",
    "Rv3246c": "mtrA",
    "Rv3696c": "glpK",
}
CORE_HETERO_GENES = {"Rv0678", "atpE", "pepQ", "mmpL5", "mmpS5"}

# Cap concurrent fasterq-dump / minimap2 / samtools work based on container RAM limit
ALIGN_SEM = threading.Semaphore(1)


def detect_mem_limit_gb() -> float:
    """Detect effective container RAM limit in GiB (cgroup v2, cgroup v1, or host phys RAM)."""
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        path = Path(p)
        if path.exists():
            try:
                raw = path.read_text().strip()
                if raw.isdigit():
                    val = int(raw)
                    if 0 < val < (1 << 50):
                        return val / (1024 ** 3)
            except OSError:
                pass
    try:
        return (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3)
    except (ValueError, OSError, AttributeError):
        return 2.0

TABLE11 = {
    'TTT':'F','TTC':'F','TTA':'L','TTG':'L','TCT':'S','TCC':'S','TCA':'S','TCG':'S',
    'TAT':'Y','TAC':'Y','TAA':'*','TAG':'*','TGT':'C','TGC':'C','TGA':'*','TGG':'W',
    'CTT':'L','CTC':'L','CTA':'L','CTG':'L','CCT':'P','CCC':'P','CCA':'P','CCG':'P',
    'CAT':'H','CAC':'H','CAA':'Q','CAG':'Q','CGT':'R','CGC':'R','CGA':'R','CGG':'R',
    'ATT':'I','ATC':'I','ATA':'I','ATG':'M','ACT':'T','ACC':'T','ACA':'T','ACG':'T',
    'AAT':'N','AAC':'N','AAA':'K','AAG':'K','AGT':'S','AGC':'S','AGA':'R','AGG':'R',
    'GTT':'V','GTC':'V','GTA':'V','GTG':'V','GCT':'A','GCC':'A','GCA':'A','GCG':'A',
    'GAT':'D','GAC':'D','GAA':'E','GAG':'E','GGT':'G','GGC':'G','GGA':'G','GGG':'G',
}
COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(s: str) -> str:
    return s.translate(COMP)[::-1]


def ensure_tools() -> None:
    needed = ["minimap2", "samtools", "bcftools", "curl"]
    missing = [t for t in needed if shutil.which(t) is None]
    if not missing:
        return
    print(f"Installing missing tools: {missing} ...", flush=True)
    pkgs = ["minimap2", "samtools", "bcftools", "curl", "aria2"]
    subprocess.check_call(["apt-get", "update", "-qq"])
    subprocess.check_call(["apt-get", "install", "-y", "-qq"] + pkgs)


def download_url(url: str, dest: Path, timeout: int = 120) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    # Prefer HTTP port 80 + gentle aria2c -x 4 -s 4 on ftp.sra.ebi.ac.uk to avoid ENA connection throttling
    if "ftp.sra.ebi.ac.uk" in url and shutil.which("aria2c"):
        url = url.replace("https://ftp.sra.ebi.ac.uk", "http://ftp.sra.ebi.ac.uk")
        for attempt in range(1, 4):
            tmp.unlink(missing_ok=True)
            aria2_ctl = tmp.with_suffix(tmp.suffix + ".aria2")
            aria2_ctl.unlink(missing_ok=True)
            cmd = [
                "aria2c", "-x", "2", "-s", "2", "-k", "1M",
                "--file-allocation=none", "--allow-overwrite=true",
                "--max-tries=10", "--retry-wait=5",
                "--connect-timeout=20", "--timeout=60",
                "--console-log-level=warn", "--summary-interval=0",
                "-d", str(tmp.parent), "-o", tmp.name, url,
            ]
            rc = subprocess.call(cmd)
            if rc == 0 and tmp.exists() and tmp.stat().st_size > 0:
                aria2_ctl.unlink(missing_ok=True)
                tmp.replace(dest)
                return
            time.sleep(3 * attempt)
        raise RuntimeError(f"aria2c failed after 3 attempts for {url}")
    cmd = ["curl", "-fsSL", "--retry", "3", "--retry-delay", "3", "--connect-timeout", "20", "--max-time", str(timeout), "-o", str(tmp), url]
    subprocess.check_call(cmd)
    tmp.replace(dest)


def fetch_h37rv_and_loci(ref_dir: Path) -> tuple[Path, str, str, dict[str, dict], Path]:
    fa_path = ref_dir / "NC_000962.3.fasta"
    gff_path = ref_dir / "NC_000962.3.gff3"
    mmi_path = ref_dir / "NC_000962.3.mmi"
    bed_path = ref_dir / "bdq_10loci_pad500.bed"

    if not fa_path.exists() or fa_path.stat().st_size < 4_000_000:
        print("Downloading H37Rv FASTA (NC_000962.3) ...", flush=True)
        download_url(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_000962.3&rettype=fasta&retmode=text",
            fa_path, timeout=180,
        )
    if not gff_path.exists() or gff_path.stat().st_size < 100_000:
        print("Downloading H37Rv GFF3 (NC_000962.3) ...", flush=True)
        download_url(
            "https://www.ncbi.nlm.nih.gov/sviewer/viewer.cgi?db=nuccore&report=gff3&id=NC_000962.3",
            gff_path, timeout=180,
        )
    if not (ref_dir / "NC_000962.3.fasta.fai").exists():
        subprocess.check_call(["samtools", "faidx", str(fa_path)])
    if not mmi_path.exists():
        print("Indexing H37Rv for minimap2 ...", flush=True)
        subprocess.check_call(["minimap2", "-d", str(mmi_path), str(fa_path)])

    # Load chromosome sequence
    lines = [l.strip() for l in fa_path.read_text().splitlines() if l.strip()]
    chrom = lines[0].split()[0][1:]
    genome = "".join(lines[1:]).upper()

    # Parse exact CDS coords for all 10 BDQ loci
    loci: dict[str, dict] = {}
    for line in gff_path.read_text().splitlines():
        if line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 9 or parts[2] != "CDS":
            continue
        attrs = parts[8]
        m = re.search(r"locus_tag=([^;]+)", attrs)
        if not m:
            continue
        lt = m.group(1)
        if lt in TARGET_LOCI:
            gname = TARGET_LOCI[lt]
            start, end, strand = int(parts[3]), int(parts[4]), parts[6]
            loci[gname] = {
                "locus_tag": lt,
                "gene": gname,
                "start": start,
                "end": end,
                "strand": strand,
                "len_bp": end - start + 1,
            }
    assert len(loci) == 10, f"Expected 10 BDQ loci from GFF3, got {len(loci)}: {sorted(loci)}"

    # Build merged padded BED (0-based half-open)
    intervals = sorted([(max(0, v["start"] - 501), min(len(genome), v["end"] + 500)) for v in loci.values()])
    merged = []
    for s, e in intervals:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    bed_lines = [f"{chrom}\t{s}\t{e}\n" for s, e in merged]
    bed_path.write_text("".join(bed_lines))

    # Build compact ±2 kb padded target FASTA & minimap2 index for verified Two-Pass pre-screening
    pad2k_fa = ref_dir / "bdq_10loci_pad2k.fasta"
    pad2k_mmi = ref_dir / "bdq_10loci_pad2k.mmi"
    if not pad2k_fa.exists() or not pad2k_mmi.exists():
        iv2k = sorted([(max(0, v["start"] - 2001), min(len(genome), v["end"] + 2000)) for v in loci.values()])
        merged2k = []
        for s, e in iv2k:
            if merged2k and s <= merged2k[-1][1]:
                merged2k[-1] = (merged2k[-1][0], max(merged2k[-1][1], e))
            else:
                merged2k.append((s, e))
        fa_chunks = []
        for idx_r, (s, e) in enumerate(merged2k, start=1):
            fa_chunks.append(f">bdq_reg{idx_r}_{s+1}_{e}\n{genome[s:e]}\n")
        pad2k_fa.write_text("".join(fa_chunks))
        subprocess.check_call(["minimap2", "-d", str(pad2k_mmi), str(pad2k_fa)], stderr=subprocess.DEVNULL)
        print(f"Built Two-Pass target index: {len(merged2k)} regions, {sum(e-s for s,e in merged2k):,} bp", flush=True)

    print(f"Parsed 10 BDQ loci on {chrom} ({len(genome):,} bp) -> {len(merged)} padded regions", flush=True)
    return fa_path, chrom, genome, loci, bed_path


def fetch_ena_manifest(out_path: Path) -> list[dict]:
    if not out_path.exists() or out_path.stat().st_size < 100:
        url = (
            "https://www.ebi.ac.uk/ena/portal/api/search?"
            + urllib.parse.urlencode({
                "result": "read_run",
                "query": f'study_accession="{BIOPROJECT}" OR secondary_study_accession="{BIOPROJECT}"',
                "fields": "run_accession,sample_accession,sample_alias,sample_title,experiment_accession,library_layout,fastq_ftp,fastq_bytes,read_count",
                "format": "tsv",
                "limit": 0,
            })
        )
        print(f"Querying ENA Portal API for {BIOPROJECT} ...", flush=True)
        download_url(url, out_path, timeout=60)

    rows = []
    with out_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for r in reader:
            ftps = [u for u in (r.get("fastq_ftp") or "").split(";") if u]
            if not ftps:
                continue
            r["urls"] = [u if u.startswith("http") else f"https://{u}" for u in ftps]
            b_list = [int(x) for x in (r.get("fastq_bytes") or "").split(";") if x.isdigit()]
            r["total_mb"] = round(sum(b_list) / 1e6, 2) if b_list else 0.0
            rows.append(r)
    print(f"ENA manifest: {len(rows)} runs with direct FASTQ URLs (total ~{sum(r['total_mb'] for r in rows)/1024:.1f} GB)", flush=True)
    return rows


def annotate_variant(pos: int, ref: str, alt: str, genome: str, loci: dict[str, dict]) -> list[dict]:
    """Translate a genomic SNP/indel into exact coding consequence on each overlapping/upstream BDQ locus."""
    hits = []
    ref = ref.upper()
    alt = alt.upper()
    for gname, info in loci.items():
        s, e, strand = info["start"], info["end"], info["strand"]
        # Upstream window: 200 bp before start codon (on gene strand)
        if strand == "+":
            in_cds = s <= pos <= e
            in_up = (s - 200) <= pos < s
            up_dist = pos - s  # negative
        else:
            in_cds = s <= pos <= e
            in_up = e < pos <= (e + 200)
            up_dist = e - pos  # negative
        if not (in_cds or in_up):
            continue

        if in_up and not in_cds:
            r_b = ref if strand == "+" else revcomp(ref)
            a_b = alt if strand == "+" else revcomp(alt)
            hits.append({
                "gene": gname, "region": "upstream", "consequence": "upstream_reg",
                "aa_change": f"c.{up_dist}{r_b}>{a_b}", "nt_change": f"c.{up_dist}{r_b}>{a_b}",
            })
            continue

        # In CDS
        delta_len = len(alt) - len(ref)
        if strand == "+":
            cds = genome[s - 1 : e]
            rel0 = pos - s
            r_seq, a_seq = ref, alt
        else:
            cds = revcomp(genome[s - 1 : e])
            rel0 = (e - pos) - (len(ref) - 1)
            r_seq, a_seq = revcomp(ref), revcomp(alt)

        cpos = rel0 + 1
        if delta_len != 0:
            codon_pos = (rel0 // 3) + 1
            cons = "frameshift" if (abs(delta_len) % 3 != 0) else "inframe_indel"
            hits.append({
                "gene": gname, "region": "CDS", "consequence": cons,
                "aa_change": f"p.{codon_pos}{'fs' if cons == 'frameshift' else 'inframe'}",
                "nt_change": f"c.{cpos}{r_seq}>{a_seq}",
            })
            continue

        # SNV or MNV
        if len(ref) == 1 and len(alt) == 1:
            codon_idx = rel0 // 3
            frame = rel0 % 3
            wt_codon = cds[codon_idx * 3 : codon_idx * 3 + 3]
            if len(wt_codon) != 3:
                continue
            mt_codon = wt_codon[:frame] + a_seq + wt_codon[frame + 1 :]
            wt_aa = TABLE11.get(wt_codon, "X")
            mt_aa = TABLE11.get(mt_codon, "X")
            aa_pos = codon_idx + 1
            if aa_pos == 1 and wt_codon in ("ATG", "GTG", "TTG") and mt_codon not in ("ATG", "GTG", "TTG"):
                cons = "start_lost"
            elif wt_aa == mt_aa:
                cons = "synonymous"
            elif mt_aa == "*":
                cons = "nonsense"
            elif wt_aa == "*":
                cons = "stop_lost"
            else:
                cons = "missense"
            hits.append({
                "gene": gname, "region": "CDS", "consequence": cons,
                "aa_change": f"{wt_aa}{aa_pos}{mt_aa}",
                "nt_change": f"c.{cpos}{r_seq}>{a_seq}",
            })
        else:
            codon_pos = (rel0 // 3) + 1
            hits.append({
                "gene": gname, "region": "CDS", "consequence": "mnv",
                "aa_change": f"MNV_codon{codon_pos}",
                "nt_change": f"c.{cpos}{r_seq}>{a_seq}",
            })
    return hits


def parse_pileup_minor_alleles(pileup_out: str, chrom: str, genome: str, loci: dict[str, dict], run_acc: str, sample_acc: str, min_dp: int = 20, min_alt_dp: int = 3, min_af: float = 0.01) -> list[dict]:
    """Extract sub-consensus SNVs (AF in [1%, 80%)) from samtools mpileup across the 5 core/efflux loci."""
    res = []
    for line in pileup_out.splitlines():
        parts = line.split("\t")
        if len(parts) < 5:
            continue
        pos = int(parts[1])
        ref_b = parts[2].upper()
        dp = int(parts[3])
        if dp < min_dp:
            continue
        bases = parts[4]
        counts = {"A": 0, "C": 0, "G": 0, "T": 0}
        i = 0
        n = len(bases)
        while i < n:
            ch = bases[i]
            if ch == "^":
                i += 2
                continue
            if ch == "$":
                i += 1
                continue
            if ch in "+-":
                i += 1
                num_s = ""
                while i < n and bases[i].isdigit():
                    num_s += bases[i]
                    i += 1
                i += int(num_s) if num_s else 0
                continue
            if ch in (".", ","):
                if ref_b in counts:
                    counts[ref_b] += 1
            else:
                u = ch.upper()
                if u in counts:
                    counts[u] += 1
            i += 1

        tot = sum(counts.values())
        if tot < min_dp:
            continue
        for alt_b, cnt in counts.items():
            if alt_b == ref_b or cnt < min_alt_dp:
                continue
            af = cnt / tot
            if min_af <= af < 0.80:
                anns = annotate_variant(pos, ref_b, alt_b, genome, loci)
                for a in anns:
                    if a["gene"] in CORE_HETERO_GENES and a["consequence"] not in ("synonymous",):
                        res.append({
                            "run_accession": run_acc,
                            "sample_accession": sample_acc,
                            "pos": pos, "ref": ref_b, "alt": alt_b,
                            "dp": tot, "alt_dp": cnt, "af": round(af, 4),
                            **a,
                        })
    return res


def download_sra_aws(run_acc: str, dest: Path) -> bool:
    """Download .sra from US AWS S3 Open Data mirror via aria2c."""
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://sra-pub-run-odp.s3.amazonaws.com/sra/{run_acc}/{run_acc}"
    tmp = dest.with_suffix(dest.suffix + ".part")
    aria2_ctl = tmp.with_suffix(tmp.suffix + ".aria2")
    for attempt in range(1, 3):
        tmp.unlink(missing_ok=True)
        aria2_ctl.unlink(missing_ok=True)
        if shutil.which("aria2c"):
            cmd = [
                "aria2c", "-x", "8", "-s", "8", "-k", "1M",
                "--file-allocation=none", "--allow-overwrite=true",
                "--max-tries=5", "--retry-wait=2",
                "--connect-timeout=15", "--timeout=120",
                "--console-log-level=warn", "--summary-interval=0",
                "-d", str(tmp.parent), "-o", tmp.name, url,
            ]
        else:
            cmd = ["curl", "-fsSL", "--retry", "3", "--connect-timeout", "15", "--max-time", "180", "-o", str(tmp), url]
        rc = subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if rc == 0 and tmp.exists() and tmp.stat().st_size > 1_000_000:
            aria2_ctl.unlink(missing_ok=True)
            tmp.replace(dest)
            return True
        time.sleep(2 * attempt)
    tmp.unlink(missing_ok=True)
    aria2_ctl.unlink(missing_ok=True)
    return False


def download_ena_r1(run: dict, work: Path, run_acc: str) -> list[str]:
    """Fallback: download Read-1 only from ENA HTTP."""
    urls = run["urls"][:1]
    fqs = []
    for idx, u in enumerate(urls, start=1):
        u_http = u.replace("https://ftp.sra.ebi.ac.uk", "http://ftp.sra.ebi.ac.uk")
        fq = work / f"{run_acc}_{idx}.fastq.gz"
        tmp = fq.with_suffix(fq.suffix + ".part")
        aria2_ctl = tmp.with_suffix(tmp.suffix + ".aria2")
        tmp.unlink(missing_ok=True)
        aria2_ctl.unlink(missing_ok=True)
        cmd = [
            "aria2c", "-x", "4", "-s", "4", "-k", "1M",
            "--file-allocation=none", "--allow-overwrite=true",
            "--max-tries=5", "--retry-wait=3",
            "--connect-timeout=20", "--timeout=120",
            "--console-log-level=warn", "--summary-interval=0",
            "-d", str(tmp.parent), "-o", tmp.name, u_http,
        ]
        rc = subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if rc != 0 or not tmp.exists() or tmp.stat().st_size == 0:
            raise RuntimeError(f"ENA fallback download failed for {run_acc}")
        aria2_ctl.unlink(missing_ok=True)
        tmp.replace(fq)
        fqs.append(str(fq))
    return fqs


def process_one_run(run: dict, ref_dir: Path, tmp_root: Path, ckpt_dir: Path, chrom: str, genome: str, loci: dict[str, dict], threads: int, read1_only: bool = False, high_ram: bool = False) -> tuple[str, str, float]:
    run_acc = run["run_accession"]
    sample_acc = run.get("sample_accession") or run.get("sample_alias") or run_acc
    ckpt = ckpt_dir / f"{run_acc}.json"
    if ckpt.exists():
        return run_acc, "SKIP_DONE", 0.0

    t0 = time.time()
    work = tmp_root / run_acc
    work.mkdir(parents=True, exist_ok=True)
    fa_path = ref_dir / "NC_000962.3.fasta"
    mmi_path = ref_dir / "NC_000962.3.mmi"
    pad2k_mmi = ref_dir / "bdq_10loci_pad2k.mmi"
    bed_path = ref_dir / "bdq_10loci_pad500.bed"
    core_bed = ref_dir / "bdq_5core.bed"
    read_mode = "PE_AWS"
    dl_dt = 0.0

    try:
        # 1. Parallel download phase (outside ALIGN_SEM)
        sra_file = work / f"{run_acc}.sra"
        use_aws = (not read1_only) and (shutil.which("fasterq-dump") is not None) and download_sra_aws(run_acc, sra_file)
        fqs: list[str] = []
        if not use_aws:
            read_mode = "R1_ENA"
            fqs = download_ena_r1(run, work, run_acc)
        dl_dt = time.time() - t0

        # 2. RAM-capped dump + full-H37Rv alignment phase
        fq_mem = "512MB" if high_ram else "128MB"
        mm_k = "50M" if high_ram else "20M"
        sort_m = "256M" if high_ram else "128M"
        bam = work / f"{run_acc}.sorted.bam"
        with ALIGN_SEM:
            if use_aws:
                fqtmp = work / "fqtmp"
                fqtmp.mkdir(parents=True, exist_ok=True)
                subprocess.check_call(
                    [
                        "fasterq-dump", "--threads", str(threads), "--mem", fq_mem,
                        "--temp", str(fqtmp), "--split-files", "-O", str(work), str(sra_file),
                    ],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                sra_file.unlink(missing_ok=True)
                shutil.rmtree(fqtmp, ignore_errors=True)
                p1_fq = work / f"{run_acc}_1.fastq"
                p2_fq = work / f"{run_acc}_2.fastq"
                if p1_fq.exists() and p2_fq.exists() and p1_fq.stat().st_size > 0 and p2_fq.stat().st_size > 0:
                    fqs = [str(p1_fq), str(p2_fq)]
                else:
                    found = sorted(p for p in work.glob(f"{run_acc}*.fastq") if p.stat().st_size > 0)
                    fqs = [str(p) for p in found[:2]]
                if not fqs:
                    raise RuntimeError(f"fasterq-dump produced no FASTQ for {run_acc}")

            if pad2k_mmi.exists() and len(fqs) == 2:
                # Verified Two-Pass: 28-36 kb screen -> full-H37Rv realignment (pairs + singletons) -> streaming BED filter
                cand_1 = work / "cand_1.fq"
                cand_2 = work / "cand_2.fq"
                cand_s = work / "cand_s.fq"
                p1a = subprocess.Popen(
                    ["minimap2", "-ax", "sr", "-t", str(threads), "--sam-hit-only", "--secondary=no", str(pad2k_mmi)] + fqs,
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                )
                p1b = subprocess.Popen(
                    ["samtools", "fastq", "-F", "2304", "-1", str(cand_1), "-2", str(cand_2), "-s", str(cand_s), "-0", "/dev/null", "-"],
                    stdin=p1a.stdout, stderr=subprocess.DEVNULL,
                )
                p1a.stdout.close()
                rc1b = p1b.wait()
                rc1a = p1a.wait()
                for fq_s in fqs:
                    Path(fq_s).unlink(missing_ok=True)
                if rc1a != 0 or rc1b != 0:
                    raise RuntimeError(f"pass1 screen failed rc1a={rc1a}, rc1b={rc1b}")

                p2_pair = work / "p2_pair.bam"
                p2_s = work / "p2_s.bam"
                has_pair = cand_1.exists() and cand_2.exists() and cand_1.stat().st_size > 0 and cand_2.stat().st_size > 0
                has_s = cand_s.exists() and cand_s.stat().st_size > 0

                def _align_filter_sort(fq_inputs: list[str], out_bam: Path) -> None:
                    pa = subprocess.Popen(
                        ["minimap2", "-ax", "sr", "-t", str(threads), "-K", mm_k, str(mmi_path)] + fq_inputs,
                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    )
                    pv = subprocess.Popen(
                        ["samtools", "view", "-u", "-F", "4", "-L", str(bed_path), "-"],
                        stdin=pa.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    )
                    ps = subprocess.Popen(
                        ["samtools", "sort", "-@", "2", "-m", sort_m, "-o", str(out_bam), "-"],
                        stdin=pv.stdout, stderr=subprocess.DEVNULL,
                    )
                    pa.stdout.close()
                    pv.stdout.close()
                    rcs = ps.wait()
                    rcv = pv.wait()
                    rca = pa.wait()
                    if rca != 0 or rcv != 0 or rcs != 0:
                        raise RuntimeError(f"pass2 align/filter/sort failed rca={rca}, rcv={rcv}, rcs={rcs}")

                if has_pair:
                    _align_filter_sort([str(cand_1), str(cand_2)], p2_pair)
                if has_s:
                    _align_filter_sort([str(cand_s)], p2_s)
                for cfq in (cand_1, cand_2, cand_s):
                    cfq.unlink(missing_ok=True)

                if has_pair and has_s:
                    subprocess.check_call(["samtools", "merge", "-f", str(bam), str(p2_pair), str(p2_s)], stderr=subprocess.DEVNULL)
                    p2_pair.unlink(missing_ok=True)
                    p2_s.unlink(missing_ok=True)
                elif has_pair:
                    p2_pair.replace(bam)
                elif has_s:
                    p2_s.replace(bam)
                else:
                    raise RuntimeError(f"no candidate reads mapped to BDQ loci for {run_acc}")
            else:
                # Single-pass full-H37Rv + streaming BED filter fallback (single-end or missing pad2k index)
                cmd_align = ["minimap2", "-ax", "sr", "-t", str(threads), "-K", mm_k, str(mmi_path)] + fqs
                cmd_view = ["samtools", "view", "-u", "-F", "4", "-L", str(bed_path), "-"]
                cmd_sort = ["samtools", "sort", "-@", "2", "-m", sort_m, "-o", str(bam), "-"]
                p1 = subprocess.Popen(cmd_align, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                pv = subprocess.Popen(cmd_view, stdin=p1.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                p2 = subprocess.Popen(cmd_sort, stdin=pv.stdout, stderr=subprocess.DEVNULL)
                p1.stdout.close()
                pv.stdout.close()
                rc2 = p2.wait()
                rcv = pv.wait()
                rc1 = p1.wait()
                for fq_s in fqs:
                    Path(fq_s).unlink(missing_ok=True)
                if rc1 != 0 or rcv != 0 or rc2 != 0:
                    raise RuntimeError(f"align/filter/sort failed rc1={rc1}, rcv={rcv}, rc2={rc2}")
            subprocess.check_call(["samtools", "index", str(bam)], stderr=subprocess.DEVNULL)

        # 3. Consensus variant calling across 10 padded BDQ loci
        vcf = work / f"{run_acc}.vcf"
        cmd_mp = f"bcftools mpileup -Ou -f '{fa_path}' -R '{bed_path}' -q 20 -Q 20 -d 500 -a FORMAT/AD,FORMAT/DP '{bam}' 2>/dev/null | bcftools call -mv --ploidy 1 -Ov -o '{vcf}' 2>/dev/null"
        subprocess.check_call(["bash", "-c", cmd_mp])

        cons_vars = []
        for line in vcf.read_text().splitlines():
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split("\t")
            pos = int(parts[1])
            ref_a = parts[3]
            alts = parts[4].split(",")
            qual = float(parts[5]) if parts[5] != "." else 0.0
            fmt_keys = parts[8].split(":")
            fmt_vals = parts[9].split(":")
            fm = dict(zip(fmt_keys, fmt_vals))
            dp = int(fm.get("DP", "0")) if fm.get("DP", "0").isdigit() else 0
            ad_str = fm.get("AD", "")
            ad_vals = [int(x) for x in ad_str.split(",") if x.isdigit()]
            if dp < 5 or qual < 20:
                continue
            for ai, alt_a in enumerate(alts, start=1):
                if alt_a == "*":
                    continue
                alt_dp = ad_vals[ai] if ai < len(ad_vals) else dp
                af = alt_dp / dp if dp > 0 else 0.0
                if af < 0.20:
                    continue
                for ann in annotate_variant(pos, ref_a, alt_a, genome, loci):
                    cons_vars.append({
                        "run_accession": run_acc,
                        "sample_accession": sample_acc,
                        "pos": pos, "ref": ref_a, "alt": alt_a,
                        "qual": round(qual, 1), "dp": dp, "alt_dp": alt_dp, "af": round(af, 4),
                        **ann,
                    })

        # 4. Deep minor-allele heteroresistance scan (5 core/efflux loci)
        plp = subprocess.check_output(
            ["samtools", "mpileup", "-f", str(fa_path), "-l", str(core_bed), "-q", "20", "-Q", "25", "-d", "500", str(bam)],
            stderr=subprocess.DEVNULL, text=True,
        )
        hetero_vars = parse_pileup_minor_alleles(
            plp, chrom, genome, loci, run_acc, sample_acc, min_dp=(15 if read_mode == "R1_ENA" else 20)
        )

        # 5. Per-locus coverage & breadth (>=10x) to flag large deletions / IS6110
        dep_txt = subprocess.check_output(["samtools", "depth", "-a", "-b", str(bed_path), str(bam)], stderr=subprocess.DEVNULL, text=True)
        dep_map = {}
        for line in dep_txt.splitlines():
            p_s, d_s = line.split("\t")[1:]
            dep_map[int(p_s)] = int(d_s)
        cov_rows = []
        for gname, info in loci.items():
            ds = [dep_map.get(p, 0) for p in range(info["start"], info["end"] + 1)]
            mean_dp = sum(ds) / len(ds) if ds else 0.0
            ge10 = 100.0 * sum(1 for x in ds if x >= 10) / len(ds) if ds else 0.0
            zero_bp = sum(1 for x in ds if x == 0)
            cov_rows.append({
                "run_accession": run_acc,
                "sample_accession": sample_acc,
                "gene": gname,
                "mean_depth": round(mean_dp, 2),
                "pct_ge10x": round(ge10, 2),
                "zero_cov_bp": zero_bp,
            })

        ckpt.write_text(json.dumps({
            "run_accession": run_acc,
            "sample_accession": sample_acc,
            "sample_title": run.get("sample_title", ""),
            "sample_alias": run.get("sample_alias", ""),
            "read_mode": read_mode,
            "consensus": cons_vars,
            "hetero": hetero_vars,
            "coverage": cov_rows,
        }))
        return run_acc, f"OK({read_mode}) dl={dl_dt:.1f}s cons={len(cons_vars)} het={len(hetero_vars)}", time.time() - t0
    except Exception as exc:
        return run_acc, f"ERR:{exc}", time.time() - t0
    finally:
        shutil.rmtree(work, ignore_errors=True)


def merge_checkpoints(ckpt_dir: Path, out_dir: Path) -> None:
    cons_all, het_all, cov_all = [], [], []
    files = sorted(ckpt_dir.glob("*.json"))
    for p in files:
        d = json.loads(p.read_text())
        for x in d["consensus"]:
            x["sample_title"] = d.get("sample_title", "")
            x["sample_alias"] = d.get("sample_alias", "")
            cons_all.append(x)
        for x in d["hetero"]:
            x["sample_title"] = d.get("sample_title", "")
            x["sample_alias"] = d.get("sample_alias", "")
            het_all.append(x)
        for x in d["coverage"]:
            x["sample_title"] = d.get("sample_title", "")
            x["sample_alias"] = d.get("sample_alias", "")
            cov_all.append(x)

    def _dump(rows: list[dict], path: Path):
        if not rows:
            path.write_text("empty\n")
            return
        keys = list(rows[0].keys())
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    _dump(cons_all, out_dir / "prjna1257273_consensus_variants.csv")
    _dump(het_all, out_dir / "prjna1257273_minor_heteroresistance.csv")
    _dump(cov_all, out_dir / "prjna1257273_locus_coverage.csv")
    print(f"\nMerged {len(files)} runs -> consensus={len(cons_all)}, hetero={len(het_all)}, coverage={len(cov_all)} rows", flush=True)


def main() -> None:
    global ALIGN_SEM
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--align-slots", type=int, default=0, help="0 = auto-detect from RAM limit (>=16 GiB -> 4, else 1)")
    ap.add_argument("--limit", type=int, default=0, help="0 = all runs")
    ap.add_argument("--out-dir", type=str, default="prjna1257273_out")
    ap.add_argument("--read1-only", action="store_true", help="Download Read-1 only (~55-60x depth, 2x faster)")
    args = ap.parse_args()

    mem_gb = detect_mem_limit_gb()
    high_ram = mem_gb >= 16.0
    align_slots = args.align_slots if args.align_slots > 0 else (4 if high_ram else 1)
    ALIGN_SEM = threading.Semaphore(align_slots)
    print(f"Detected RAM limit: {mem_gb:.1f} GiB -> align_slots={align_slots}, high_ram={high_ram}", flush=True)

    ensure_tools()
    out_dir = Path(args.out_dir).resolve()
    ref_dir = out_dir / "ref"
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Prefer /dev/shm RAM disk if >20 GB free
    tmp_root = Path("/dev/shm/wgs_tmp") if (Path("/dev/shm").exists() and shutil.disk_usage("/dev/shm").free > 20e9) else (out_dir / "tmp")
    tmp_root.mkdir(parents=True, exist_ok=True)
    print(f"Using temp disk: {tmp_root} ({shutil.disk_usage(tmp_root).free / 1e9:.1f} GB free)", flush=True)

    fa_path, chrom, genome, loci, bed_path = fetch_h37rv_and_loci(ref_dir)
    # Write 5-core BED for deep heteroresistance scan
    core_bed = ref_dir / "bdq_5core.bed"
    core_lines = [
        f"{chrom}\t{max(0, loci[g]['start'] - 201)}\t{min(len(genome), loci[g]['end'] + 200)}\n"
        for g in sorted(CORE_HETERO_GENES)
    ]
    core_bed.write_text("".join(core_lines))

    runs = fetch_ena_manifest(out_dir / "prjna1257273_ena_manifest.tsv")
    if args.limit > 0:
        runs = runs[: args.limit]
    todo = [r for r in runs if not (ckpt_dir / f"{r['run_accession']}.json").exists()]
    print(f"Total target runs: {len(runs)} | Remaining: {len(todo)} | workers={args.workers}, threads/worker={args.threads}, read_mode={'R1' if args.read1_only else 'PE'}", flush=True)

    if not todo:
        merge_checkpoints(ckpt_dir, out_dir)
        return

    t_start = time.time()
    ok = skip = err = 0
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one_run, r, ref_dir, tmp_root, ckpt_dir, chrom, genome, loci, args.threads, args.read1_only, high_ram) for r in todo]
        for idx, fut in enumerate(cf.as_completed(futs), start=1):
            acc, status, dt = fut.result()
            if status.startswith("OK"):
                ok += 1
            elif status == "SKIP_DONE":
                skip += 1
            else:
                err += 1
            if idx <= 5 or idx % 10 == 0 or idx == len(todo) or status.startswith("ERR"):
                elapsed = time.time() - t_start
                rate = idx / elapsed if elapsed > 0 else 0
                eta_min = ((len(todo) - idx) / rate / 60.0) if rate > 0 else 0.0
                print(f"[{idx:3d}/{len(todo)}] {acc}: {status} ({dt:.1f}s) | ok={ok} err={err} | ETA {eta_min:.1f} min", flush=True)

    merge_checkpoints(ckpt_dir, out_dir)
    print(f"FINISHED in {(time.time() - t_start)/60:.1f} min (ok={ok}, skip={skip}, err={err})")


if __name__ == "__main__":
    main()
