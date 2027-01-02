"""
End-to-end retrieval/alignment benchmark across a spread of real protein
sizes. Always benchmarks Proteogram (query_similar_proteins.py); optionally
also benchmarks one or more structure-search baselines -- Foldseek, US-align,
GTalign -- serially, on the IDENTICAL set of query proteins, so the resulting
runtimes are directly comparable. Plots mean wall-clock runtime with +/- 1 std
error bars vs. protein length, one line per method (log-scale y-axis, since
methods can differ by orders of magnitude).

Each protein is benchmarked by invoking the method's own CLI as a subprocess
(fresh process each time, matching how these tools are actually run) and
timing it. Proteogram additionally self-reports a PERFORMANCE REPORT with a
TOTAL line (see query_similar_proteins.py), which is parsed instead of an
external wall-clock measurement since it excludes this script's own overhead;
the three baselines are timed by wall-clock around the subprocess call, same
as `time <command>` in the examples below.

Prerequisites:
  - Proteogram: config.yml (in --config_dir) with model_file and embed_file set,
    same as query_similar_proteins.py.
  - --pdb_dir: root of the PDBFileName files referenced in the annotation TSV,
    laid out in SCOPeID[2:4]/ subdirectories (config.yml scope_structures_dir).
  - Any --bench_* baseline: --corpus_structures_dir, a directory of the SAME
    corpus proteins as raw PDB/ent structure files (not proteogram images) --
    e.g. produced alongside the Proteogram corpus embeddings so all methods
    search an identical corpus. create_corpus_embeddings.py's
    --output_corpus_list flag can help build the file list for this directory.
  - --bench_usalign specifically: --corpus_list_file, US-align's -dir1
    companion list of corpus structure filenames.
  - Foldseek/US-align/GTalign binaries on your benchmarking machine (paths
    configurable via --foldseek_bin/--usalign_bin/--gtalign_bin).

Proteogram's proteogram-creation step runs a short MD relaxation per protein --
on the order of 10-30s with cg_method 'martini' (as seen in earlier manual
trials), much slower with 'atomistic'. Run with --dry_run first to see the
picked proteins and estimated run count, and consider --limit for a smoke test.

Usage:
    cd scripts/v2

    # Proteogram only
    python ../utilities/benchmark_retrieval.py \
        --tsv_file ../data/annot_files/ProteogramData_RCSB_PDBe_AnnotationsLookup_scope2.08_all_40_pdb_filtered_cg_Chains.tsv \
        --pdb_dir ../data/pdbstyle-2.08 \
        --dry_run

    # Proteogram + all three baselines
    python ../utilities/benchmark_retrieval.py \
        --tsv_file ../data/annot_files/ProteogramData_RCSB_PDBe_AnnotationsLookup_scope2.08_all_40_pdb_filtered_cg_Chains.tsv \
        --pdb_dir ../data/pdbstyle-2.08 \
        --corpus_structures_dir /path/to/..._cg_embeddings_corpus_structures \
        --corpus_list_file /path/to/..._cg_embeddings_corpus_structures.lst \
        --bench_foldseek --bench_usalign --bench_gtalign \
        --num_sizes 10 --proteins_per_size 10 --min_len 50 --max_len 500
"""
import argparse
import csv
import os
import re
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np

from scripts.utilities.benchmark_plot_utils import load_results, plot_methods


def pick_proteins(tsv_file, min_len, max_len, num_sizes, proteins_per_size):
    """Evenly spaced size buckets between min_len and max_len (by value, not
    rank), each filled with the closest --proteins_per_size distinct chains,
    without reusing a chain across buckets. Shared across every benchmarked
    method so all methods see the identical query set.
    """
    rows = []
    with open(tsv_file, newline='') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for r in reader:
            try:
                L = int(r['PDBSequenceLength'])
            except (ValueError, KeyError):
                continue
            if min_len <= L <= max_len:
                rows.append((L, r['SCOPeID'], r['PDBFileName'], r['ChainId']))

    targets = np.linspace(min_len, max_len, num_sizes)
    used = set()
    buckets = []
    for target in targets:
        candidates = sorted((r for r in rows if r[1] not in used),
                            key=lambda r: abs(r[0] - target))
        picked = candidates[:proteins_per_size]
        used.update(r[1] for r in picked)
        buckets.append((target, picked))
    return buckets


def parse_performance_report(stdout):
    """Parse the '  <step>   <seconds>s' lines of the PERFORMANCE REPORT block
    printed by query_similar_proteins.py, including the TOTAL line, into
    {step_name: seconds}. Returns {} if the block isn't found (e.g. the
    subprocess crashed before reaching it).
    """
    lines = stdout.splitlines()
    try:
        start = lines.index('PERFORMANCE REPORT')
    except ValueError:
        return {}
    timings = {}
    for line in lines[start + 1:]:
        stripped = line.strip()
        if not stripped or set(stripped) <= {'=', '-'}:
            continue
        m = re.match(r'^(.+?)\s+([\d.]+)s$', stripped)
        if not m:
            break
        timings[m.group(1).strip()] = float(m.group(2))
    return timings


def _children_cpu_seconds():
    """User + system CPU seconds consumed so far by terminated, waited-for child
    processes (and their waited-for descendants). Summed over all CPU threads,
    so it exceeds wall-clock time for multithreaded tools; GPU kernel time is
    not included."""
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return ru.ru_utime + ru.ru_stime


def _run_timed(cmd, cwd=None):
    """Run cmd, returning (returncode, elapsed_wall_seconds, cpu_seconds,
    stdout, stderr). cpu_seconds is the child's user + system CPU time (the
    delta of RUSAGE_CHILDREN; valid because runs are serial). returncode is
    None if the executable itself couldn't be launched (e.g. a bad --*_bin
    path) -- elapsed is still measured, stderr holds the OSError.
    """
    cpu0 = _children_cpu_seconds()
    start = time.perf_counter()
    try:
        proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    except OSError as exc:
        return None, time.perf_counter() - start, 0.0, '', str(exc)
    wall = time.perf_counter() - start
    cpu = _children_cpu_seconds() - cpu0
    return proc.returncode, wall, cpu, proc.stdout, proc.stderr


def run_proteogram(args, pdb_path, chain_id):
    """Run query_similar_proteins.py; parse its own PERFORMANCE REPORT TOTAL
    rather than using the wall-clock measurement, so timing excludes this
    wrapper's overhead (Python startup, tempdir creation, etc.)."""
    with tempfile.TemporaryDirectory() as out_dir:
        cmd = [sys.executable, args.query_script,
               '--pdb_file', pdb_path,
               '--chain_id', chain_id,
               '--output_dir', out_dir,
               '--top_k', str(args.top_k),
               '--sequence_len_lower_cutoff', str(args.min_len),
               '--sequence_len_upper_cutoff', str(args.max_len)]
        if args.target_size is not None:
            cmd += ['--target_size', str(args.target_size)]
        if args.cg_method is not None:
            cmd += ['--cg_method', args.cg_method]
        returncode, wall, cpu, stdout, stderr = _run_timed(cmd, cwd=args.config_dir)

    timings = parse_performance_report(stdout) if returncode is not None else {}
    ok = returncode == 0 and 'TOTAL' in timings
    return ok, timings.get('TOTAL'), wall, cpu, stderr


def run_gtalign(args, pdb_path):
    """gtalign --qrs=<query> --rfs=<corpus>/ -s <threshold> -o <out_dir>"""
    corpus = args.corpus_structures_dir.rstrip('/') + '/'
    with tempfile.TemporaryDirectory() as out_dir:
        cmd = [args.gtalign_bin, f'--qrs={pdb_path}', f'--rfs={corpus}',
               '-s', str(args.gtalign_score_threshold), '-o', out_dir]
        returncode, elapsed, cpu, _stdout, stderr = _run_timed(cmd)
    return returncode == 0, elapsed, elapsed, cpu, stderr


def run_foldseek(args, pdb_path):
    """foldseek easy-search <query> <corpus>/ <out.tsv> <tmp>/ --format-output
    "query,target,qtmscore" --alignment-type 1 --exhaustive-search 1 -e inf
    --max-seqs 10000 --gpu <0|1>"""
    # With --foldseek_db, search a target database prebuilt once (createdb, plus
    # makepaddedseqdb for --gpu 1) so database creation is a one-time cost, not
    # repeated per query; otherwise easy-search rebuilds it from the directory.
    target = args.foldseek_db or (args.corpus_structures_dir.rstrip('/') + '/')
    with tempfile.TemporaryDirectory() as work_dir:
        out_tsv = os.path.join(work_dir, 'result.tsv')
        tmp_dir = os.path.join(work_dir, 'tmp') + '/'
        cmd = [args.foldseek_bin, 'easy-search', pdb_path, target, out_tsv, tmp_dir,
               '--format-output', 'query,target,qtmscore',
               '--alignment-type', '1', '--exhaustive-search', '1',
               '-e', 'inf', '--max-seqs', '10000', '--gpu', str(args.foldseek_gpu)]
        returncode, elapsed, cpu, _stdout, stderr = _run_timed(cmd)
    return returncode == 0, elapsed, elapsed, cpu, stderr


def run_usalign(args, pdb_path):
    """USalign -mol prot -outfmt 2 -dir1 <corpus>/ <corpus_list_file> <query>"""
    corpus = args.corpus_structures_dir.rstrip('/') + '/'
    cmd = [args.usalign_bin, '-mol', 'prot', '-outfmt', '2',
           '-dir1', corpus, args.corpus_list_file, pdb_path]
    returncode, elapsed, cpu, _stdout, stderr = _run_timed(cmd)
    return returncode == 0, elapsed, elapsed, cpu, stderr


def format_error(err, keep=300):
    """Trim stderr for a one-line failure report, keeping the head as well as
    the tail. A tail-only view is actively misleading for US-align, which emits
    one 'does not exist' line per corpus entry -- the tail then names only the
    last corpus protein and hides that every entry failed.
    """
    err = (err or '').strip()
    if len(err) <= 2 * keep:
        return err
    return f'{err[:keep]} [...{len(err) - 2 * keep} chars omitted...] {err[-keep:]}'


def run_and_record(method_name, run_fn, writer, csv_file, target, L, scope_id, tag):
    """run_fn returns (ok, total_seconds, wall_seconds, cpu_seconds, stderr).
    total_seconds is the headline number (Proteogram: its self-reported TOTAL;
    baselines: external wall clock). wall_seconds is always the external
    wall clock around the subprocess (includes process start-up and imports);
    cpu_seconds is the child's user + system CPU time over all threads."""
    ok, elapsed, wall, cpu, err = run_fn()
    if ok:
        print(f'{tag} {method_name}: TOTAL {elapsed:.2f}s '
              f'(external wall {wall:.2f}s, CPU {cpu:.2f}s)')
    else:
        print(f'{tag} {method_name}: FAILED -- {format_error(err)}')
    good = ok and elapsed is not None
    writer.writerow([method_name, target, L, scope_id, ok,
                     elapsed if good else '',
                     f'{wall:.3f}' if good else '',
                     f'{cpu:.3f}' if good else ''])
    csv_file.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Benchmark end-to-end retrieval/alignment runtime across a spread of '
                     'protein sizes, optionally comparing Proteogram against Foldseek, '
                     'US-align, and/or GTalign on the identical query set.')
    parser.add_argument('--tsv_file', required=True, help='Annotation TSV file.')
    parser.add_argument('--pdb_dir', required=True,
                        help='Root directory of the PDBFileName files referenced in the '
                             'TSV (config.yml scope_structures_dir), laid out in '
                             'SCOPeID[2:4]/ subdirectories, e.g. d1tmra_.ent lives under '
                             'tm/d1tmra_.ent.')
    parser.add_argument('--query_script',
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                             '..', 'v2', 'query_similar_proteins.py'),
                        help='Path to query_similar_proteins.py.')
    parser.add_argument('--config_dir',
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                             '..', 'v2'),
                        help='Directory containing config.yml -- query_similar_proteins.py '
                             'reads it from its current working directory, so the '
                             'subprocess is run with this as cwd.')
    parser.add_argument('--min_len', type=int, default=50,
                        help='Smallest protein length (residues) to benchmark. Default: 50.')
    parser.add_argument('--max_len', type=int, default=500,
                        help='Largest protein length (residues) to benchmark. Default: 500.')
    parser.add_argument('--num_sizes', type=int, default=10,
                        help='Number of evenly spaced size buckets between --min_len and '
                             '--max_len. Default: 10.')
    parser.add_argument('--proteins_per_size', type=int, default=10,
                        help='Distinct proteins benchmarked per size bucket. Default: 10.')
    parser.add_argument('--top_k', type=int, default=5,
                        help='Passed through to query_similar_proteins.py --top_k.')
    parser.add_argument('--target_size', type=int, default=None,
                        help='Passed through to query_similar_proteins.py --target_size. '
                             'Omit to let it use the checkpoint meta (recommended).')
    parser.add_argument('--cg_method', choices=['martini', 'atomistic'], default=None,
                        help='Passed through to query_similar_proteins.py --cg_method. '
                             'Omit to use config.yml.')

    # --- Baseline methods (all optional, run serially, same query set) ---
    parser.add_argument('--bench_foldseek', action='store_true',
                        help='Also benchmark Foldseek easy-search on the same query set.')
    parser.add_argument('--bench_usalign', action='store_true',
                        help='Also benchmark US-align on the same query set.')
    parser.add_argument('--bench_gtalign', action='store_true',
                        help='Also benchmark GTalign on the same query set.')
    parser.add_argument('--corpus_structures_dir', default=None,
                        help='Directory of corpus PDB/ent structure files (the SAME corpus '
                             'proteins as the Proteogram embeddings, as raw structures) -- '
                             'required if any --bench_* flag is set. Passed as --rfs to '
                             'GTalign, the search-target directory to Foldseek, and -dir1 to '
                             'US-align.')
    parser.add_argument('--corpus_list_file', default=None,
                        help='US-align only: list file of corpus structure filenames within '
                             '--corpus_structures_dir (its -dir1 companion list). Required if '
                             '--bench_usalign is set.')
    parser.add_argument('--foldseek_bin',
                        default=os.path.expanduser('~/Documents/bin/foldseek/bin/foldseek'),
                        help='Path to the foldseek binary.')
    parser.add_argument('--usalign_bin',
                        default=os.path.expanduser('~/Documents/bin/USalign/USalign'),
                        help='Path to the USalign binary.')
    parser.add_argument('--gtalign_bin', default='gtalign',
                        help='Path to (or name on PATH of) the gtalign binary. Default: gtalign.')
    parser.add_argument('--foldseek_db', default=None,
                        help='Prebuilt Foldseek target database (path prefix) to search '
                             'instead of --corpus_structures_dir, so database creation is '
                             'not repeated per query. Build it from the same corpus with '
                             '`foldseek createdb <corpus_dir>/ <db>`, and for --foldseek_gpu 1 '
                             'also `foldseek makepaddedseqdb <db> <db>_pad` and pass <db>_pad.')
    parser.add_argument('--foldseek_gpu', type=int, default=1, choices=[0, 1],
                        help='Foldseek --gpu value. Default: 1.')
    parser.add_argument('--gtalign_score_threshold', type=float, default=0.0,
                        help='GTalign -s score threshold. Default: 0.0.')

    parser.add_argument('--out_csv', default='retrieval_benchmark_results.csv',
                        help='Per-protein raw results (one row per protein per method, '
                             'appended as it goes so a killed run can be resumed with '
                             '--resume). Default: retrieval_benchmark_results.csv.')
    parser.add_argument('--out_plot', default='retrieval_benchmark.jpg',
                        help='Output plot path (one line per benchmarked method). Default: '
                             'retrieval_benchmark.jpg.')
    parser.add_argument('--resume', action='store_true',
                        help='Skip (method, protein) pairs already recorded in --out_csv '
                             'instead of overwriting it -- so enabling a new --bench_* flag '
                             'on a later run only benchmarks the methods not already done.')
    parser.add_argument('--limit', type=int, default=None,
                        help='Only run the first N picked proteins -- useful for a smoke '
                             'test before committing to a full benchmark.')
    parser.add_argument('--dry_run', action='store_true',
                        help='Print the picked proteins and exit without running anything.')
    args = parser.parse_args()

    if (args.bench_foldseek or args.bench_usalign or args.bench_gtalign) \
            and not args.corpus_structures_dir:
        parser.error('--corpus_structures_dir is required when any --bench_* flag is set.')
    if args.bench_usalign and not args.corpus_list_file:
        parser.error('--corpus_list_file is required when --bench_usalign is set.')

    if args.bench_usalign:
        # US-align joins -dir1 with each list entry verbatim, so entries must carry
        # the structure file's extension. create_corpus_embeddings.py's
        # --output_corpus_list writes bare stems (os.path.splitext), which silently
        # yields an empty search corpus -- check up front rather than after N runs.
        with open(args.corpus_list_file) as f:
            entries = [ln.strip() for ln in f if ln.strip() and not ln.startswith('#')]
        if not entries:
            parser.error(f'--corpus_list_file {args.corpus_list_file} is empty.')
        missing = [e for e in entries
                   if not os.path.isfile(os.path.join(args.corpus_structures_dir, e))]
        if missing:
            hint = ''
            if not os.path.splitext(missing[0])[1]:
                hint = ('\n  The entries have no file extension -- this looks like the '
                        "corpus *stem* list (create_corpus_embeddings.py's "
                        '--output_corpus_list) rather than the structure-filename list '
                        'US-align needs. Regenerate it with:\n'
                        f'    ls {args.corpus_structures_dir} | sort > <list>.lst')
            parser.error(
                f'{len(missing)}/{len(entries)} entries of --corpus_list_file '
                f'{args.corpus_list_file} do not exist under --corpus_structures_dir '
                f'{args.corpus_structures_dir} (e.g. {missing[0]}).{hint}')

    methods = ['Proteogram']
    if args.bench_foldseek:
        methods.append('Foldseek')
    if args.bench_usalign:
        methods.append('US-align')
    if args.bench_gtalign:
        methods.append('GTalign')

    buckets = pick_proteins(args.tsv_file, args.min_len, args.max_len,
                            args.num_sizes, args.proteins_per_size)
    all_picks = [(target, L, scope_id, pdb_file, chain_id)
                for target, picked in buckets
                for L, scope_id, pdb_file, chain_id in picked]
    if args.limit:
        all_picks = all_picks[:args.limit]

    print(f'Methods: {", ".join(methods)}')
    print(f'{len(buckets)} size buckets between {args.min_len}-{args.max_len} residues, '
          f'{args.proteins_per_size} proteins/bucket -> {len(all_picks)} proteins, '
          f'{len(all_picks) * len(methods)} total runs planned.')
    for target, picked in buckets:
        lens = [L for L, *_ in picked]
        print(f'  target {target:6.1f}: {len(picked)} proteins, lengths {lens}')

    pdb_dir = os.path.abspath(args.pdb_dir)

    if args.dry_run:
        missing = [(scope_id, pdb_file) for _, _, scope_id, pdb_file, _ in all_picks
                  if not os.path.isfile(os.path.join(pdb_dir, scope_id[2:4], pdb_file))]
        if missing:
            print(f'\nWARNING: {len(missing)}/{len(all_picks)} structure file(s) not found '
                  f'under {pdb_dir}. First few: {missing[:5]}')
        else:
            print(f'\nAll {len(all_picks)} structure files found under {pdb_dir}.')
        print('--dry_run: exiting without benchmarking.')
        raise SystemExit(0)

    already_done = set()
    write_header = True
    if args.resume and os.path.isfile(args.out_csv):
        with open(args.out_csv, newline='') as f:
            for row in csv.DictReader(f):
                already_done.add((row.get('method') or 'Proteogram', row['scope_id']))
        write_header = False
        print(f'--resume: {len(already_done)} (method, protein) pair(s) already in '
              f'{args.out_csv}, skipping those.')

    csv_file = open(args.out_csv, 'a' if args.resume else 'w', newline='')
    writer = csv.writer(csv_file)
    if write_header:
        writer.writerow(['method', 'target_length', 'actual_length', 'scope_id', 'ok',
                         'total_seconds', 'wall_seconds', 'cpu_seconds'])
        csv_file.flush()

    for i, (target, L, scope_id, pdb_file, chain_id) in enumerate(all_picks, 1):
        pdb_path = os.path.join(pdb_dir, scope_id[2:4], pdb_file)
        tag = f'[{i}/{len(all_picks)}] {scope_id} (length {L}, target {target:.0f})'

        jobs = [('Proteogram', lambda: run_proteogram(args, pdb_path, chain_id))]
        if args.bench_foldseek:
            jobs.append(('Foldseek', lambda: run_foldseek(args, pdb_path)))
        if args.bench_usalign:
            jobs.append(('US-align', lambda: run_usalign(args, pdb_path)))
        if args.bench_gtalign:
            jobs.append(('GTalign', lambda: run_gtalign(args, pdb_path)))
        jobs = [(m, fn) for m, fn in jobs if (m, scope_id) not in already_done]
        if not jobs:
            continue

        if not os.path.isfile(pdb_path):
            print(f'{tag}: WARNING structure file not found at {pdb_path} -- skipping.')
            for method_name, _ in jobs:
                writer.writerow([method_name, target, L, scope_id, False, '', '', ''])
            csv_file.flush()
            continue

        print(f'{tag}...')
        for method_name, run_fn in jobs:
            run_and_record(method_name, run_fn, writer, csv_file, target, L, scope_id, tag)

    csv_file.close()

    by_method = load_results(args.out_csv)
    plot_methods(by_method, args.out_plot,
                title='End-to-End Runtime vs. Protein Length\n'
                      f'(mean ± 1 std, up to {args.proteins_per_size} proteins/size, '
                      f'{args.min_len}-{args.max_len} residues)')

    n_ok = sum(len(v) for lengths in by_method.values() for v in lengths.values())
    n_total = len(all_picks) * len(methods)
    print(f'\nSaved {args.out_csv} ({n_ok}/{n_total} runs succeeded) and {args.out_plot}')
