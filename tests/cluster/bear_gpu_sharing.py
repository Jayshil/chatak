"""Can several processes share one GPU with BeAR, and how does the throughput scale? Uses BeAR directly, not chatak.

For each number of processes N (--nprocs, default 1 2 4 8), it starts N worker processes with the 'spawn' start
method (as a sampler pool would). Each worker builds its own bear.TransmissionModel on the GPU, computes two warm-up
spectra, waits until all workers are ready, and then computes --calls spectra. The main process never touches CUDA.

Reported for each N:
    - whether all workers could build their GPU model and compute spectra (with the error of those that failed);
    - the throughput of all workers together (spectra per second) and the speed-up relative to N = 1;
    - the median time per spectrum in each worker;
    - whether all workers gave the same spectrum.

By default each spectrum has a grey cloud deck given as an optical-depth array (as chatak's retrievals do; most of
its cost is on the CPU, which is what several processes can share). --clear times clear spectra instead.

The GPU mode is set by the job (see submit_bear_gpu_sharing.lsf): with mode=exclusive_process the GPU accepts only one
process, unless MPS is on (mps=yes); with mode=shared, it accepts several.

Run on a GPU node:
    source tests/cluster/bear_env.sh
    python tests/cluster/bear_gpu_sharing.py
"""
import argparse
import multiprocessing
import os
import queue
import socket
import subprocess
import sys
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
LINES = ['H2O', 'CO2', 'CH4', 'CO']
NLEV = 100


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--nprocs', type=int, nargs='+', default=[1, 2, 4, 8], help='numbers of processes to test')
    parser.add_argument('--calls', type=int, default=200, help='spectra per worker')
    parser.add_argument('--resolution', type=int, default=2000)
    parser.add_argument('--wmin', type=float, default=1.)
    parser.add_argument('--wmax', type=float, default=5.)
    parser.add_argument('--clear', action='store_true', help='clear spectra instead of a cloud-deck array')
    parser.add_argument('--no-gpu', action='store_true', help='CPU (only to test this script on a CPU-only build)')
    parser.add_argument('--extension', action='store_true',
                        help="chatak's BeAR extension (bear_ext/, gray deck computed on the GPU) instead of BeAR's "
                             "Python module (cloud array copied from Python)")
    parser.add_argument('--timeout', type=float, default=900., help='seconds allowed for each N')
    return parser.parse_args()


def build_model(args):
    ## BeAR's transmission model on the GPU, and the arguments of one spectrum (as in bear_cloud_timing.py).
    import numpy as np
    sys.path.insert(0, os.path.join(HERE, '..', '..'))
    sys.path.insert(0, os.path.join(HERE, '..'))
    from chatak import bear_utils as bu, bear_model as bm
    from Check_bear import opacity_settings
    bear = bu.import_bear()
    opacities, has_cia = opacity_settings()
    settings = bm.normalize_settings(dict(opacities, use_gpu=not args.no_gpu))
    symbols = list(LINES)
    folders = [bm.find_opacity_folder(sp, settings['molecule_path'], settings['opacity_folders'], 'molecule_path')
               for sp in LINES]
    if has_cia:
        for pair in ('H2--H2', 'H2--He'):
            symbols.append(bu.BEAR_CIA[pair][0])
            folders.append(bm.find_cia_folder(pair, settings))
    symbols += ['H2', 'He']
    folders += ['Rayleigh', 'Rayleigh']

    p = np.logspace(2, -6, NLEV)
    T = np.full(NLEV, 900.)
    species = ['H2', 'He'] + LINES
    x = np.array([0., 0.15, 1e-3, 3e-5, 1e-5, 3e-4])
    x[0] = 1. - x.sum()
    mix = np.ascontiguousarray(np.tile(x, (NLEV, 1)))

    if args.extension:
        ext, reason = bu.import_bear_ext()
        if ext is None:
            raise ImportError(f"chatak's BeAR extension is not available: {reason}")
        engine = ext.TransmissionEngine(not args.no_gpu, args.resolution, [[args.wmin, args.wmax]], NLEV, symbols, folders, 1)
        grey = None
        if not args.clear:
            grey = np.zeros(NLEV - 1)
            grey[:40] = 100.                     # layers 0-39 (bottom up) opaque: a deck at ~1e-1 bar

        def spectrum():
            return engine.spectrum(1000., 7e9, 0.1, p, T, species, mix, grey, None, True, 0.01)

        spectrum.keep = (engine,)
        return spectrum, engine.nb_spectral_points

    config = bear.Config()
    config.use_gpu = not args.no_gpu
    config.forward_model_type = 'transmission'
    config.cross_section_file_path = ''
    config.wavenumber_file_path = ''
    config.spectral_disecretisation = 2
    config.spectral_resolution = args.resolution
    config.nb_omp_processes = 1
    grid = bear.SpectralGrid(config, args.wmin, args.wmax)
    nw = len(grid.wavelength_list)
    model = bear.TransmissionModel(config, grid, NLEV, symbols, folders)

    if args.clear:
        clouds = []
    else:
        clouds = np.zeros((NLEV - 1, nw))
        clouds[:40, :] = 100.                    # layers 0-39 (bottom up) opaque: a deck at ~1e-1 bar

    def spectrum():
        return model.calcSpectrum(1000., 7e9, 0.1, p, T, species, mix, clouds, True, 0.01)

    ## keep the BeAR objects alive with the closure
    spectrum.keep = (config, grid, model)
    return spectrum, nw


def worker(index, args, barrier, results):
    ## One sampler-like process: build the GPU model, wait for the others, then time args.calls spectra.
    import numpy as np
    stage = 'build'
    try:
        t0 = time.time()
        spectrum, nw = build_model(args)
        stage = 'warm-up'
        spectrum()
        first = np.asarray(spectrum(), dtype=float)
        results.put(('ready', index, time.time() - t0, nw))
    except BaseException as error:
        results.put(('error', index, stage, f'{type(error).__name__}: {error}', traceback.format_exc()))
        barrier.abort()
        return
    try:
        barrier.wait(timeout=args.timeout)
    except threading.BrokenBarrierError:
        results.put(('aborted', index))
        return
    stage = 'spectra'
    try:
        times = np.empty(args.calls)
        t_start = time.time()
        for i in range(args.calls):
            t0 = time.perf_counter()
            s = spectrum()
            times[i] = time.perf_counter() - t0
        t_end = time.time()
        last = np.asarray(s, dtype=float)
        ok = bool(np.all(np.isfinite(last))) and np.array_equal(first, last)
        results.put(('done', index, t_start, t_end, float(np.median(times)), float(np.sum(last)), ok))
    except BaseException as error:
        results.put(('error', index, stage, f'{type(error).__name__}: {error}', traceback.format_exc()))


def run(n, args):
    ## Start n workers and collect their results. Returns a dict with the outcome.
    context = multiprocessing.get_context('spawn')
    results = context.Queue()
    barrier = context.Barrier(n)
    processes = [context.Process(target=worker, args=(i, args, barrier, results), daemon=True) for i in range(n)]
    for proc in processes:
        proc.start()
    final = {}
    ready = {}
    deadline = time.time() + args.timeout
    while len(final) < n and time.time() < deadline:
        try:
            message = results.get(timeout=2.)
        except queue.Empty:
            ## nothing in the queue: a worker that has exited without a final report has crashed (e.g., in CUDA).
            ## Mark it, and release the workers waiting for it at the barrier.
            for i, proc in enumerate(processes):
                if i not in final and not proc.is_alive():
                    final[i] = ('crashed', i, proc.exitcode)
                    barrier.abort()
            continue
        kind, i = message[0], message[1]
        if kind == 'ready':
            ready[i] = message
        else:
            final[i] = message
    for i, proc in enumerate(processes):
        proc.join(timeout=10.)
        if proc.is_alive():
            proc.terminate()
            final.setdefault(i, ('timeout', i))
    return {'final': final, 'ready': ready, 'exitcodes': [proc.exitcode for proc in processes]}


def environment():
    lines = [f'Host: {socket.gethostname()}']
    try:
        query = subprocess.run(['nvidia-smi', '--query-gpu=name,compute_mode,memory.total', '--format=csv,noheader'],
                               capture_output=True, text=True, timeout=30)
        lines.append(f'GPU (name, compute mode, memory): {query.stdout.strip() or query.stderr.strip()}')
    except (OSError, subprocess.SubprocessError) as error:
        lines.append(f'nvidia-smi failed: {error}')
    for name in ('CUDA_VISIBLE_DEVICES', 'CUDA_MPS_PIPE_DIRECTORY', 'CUDA_MPS_LOG_DIRECTORY', 'LSB_DJOB_NUMPROC'):
        lines.append(f'{name} = {os.environ.get(name, "(not set)")}')
    if hasattr(os, 'sched_getaffinity'):
        lines.append(f'CPU cores available to this job: {len(os.sched_getaffinity(0))}')
    try:
        mps = subprocess.run(['pgrep', '-fl', 'nvidia-cuda-mps'], capture_output=True, text=True, timeout=10)
        lines.append(f'MPS processes on the node: {mps.stdout.strip() or "none"}')
    except (OSError, subprocess.SubprocessError):
        pass
    return lines


def main():
    args = parse_args()
    print('\n'.join(environment()), flush=True)
    print(f'Spectra: {"clear" if args.clear else "cloud deck"} ({"chatak extension" if args.extension else "BeAR Python module, cloud array"}), R = {args.resolution}, '
          f'{args.wmin}-{args.wmax} micron, {args.calls} per worker; start method: spawn\n', flush=True)

    summary = []
    base = None
    for n in args.nprocs:
        print(f'===== {n} process(es)', flush=True)
        t0 = time.time()
        outcome = run(n, args)
        final = outcome['final']
        done = [m for m in final.values() if m[0] == 'done']
        for i in range(n):
            m = final.get(i, ('no report', i))
            if m[0] == 'done':
                print(f'  worker {i}: ok, median {m[4] * 1e3:.2f} ms per spectrum, same spectrum as at the start: {m[6]}')
            elif m[0] == 'error':
                print(f'  worker {i}: FAILED at {m[2]}: {m[3]}')
                print('    ' + m[4].strip().replace('\n', '\n    '))
            elif m[0] == 'crashed':
                print(f'  worker {i}: CRASHED (exit code {m[2]})')
            else:
                print(f'  worker {i}: {m[0]}')
        if len(done) == n:
            wall = max(m[3] for m in done) - min(m[2] for m in done)
            rate = n * args.calls / wall
            base = rate if n == 1 or base is None else base
            sums = {round(m[5], 6) for m in done}
            same = len(sums) == 1 and all(m[6] for m in done)
            median = sorted(m[4] for m in done)[n // 2]
            print(f'  throughput {rate:.1f} spectra/s; speed-up vs 1 process {rate / base:.2f}; '
                  f'identical spectra in all workers: {same}')
            summary.append((n, 'ok', rate, rate / base, median, same))
        else:
            reasons = sorted({m[0] if m[0] != 'error' else f'error at {m[2]}' for m in final.values()
                              if m[0] != 'done'})
            summary.append((n, 'FAILED (' + ', '.join(reasons) + ')', None, None, None, None))
        print(f'  ({time.time() - t0:.0f} s)\n', flush=True)

    print('===== Summary')
    print(f'{"N":>3s}  {"result":28s} {"spectra/s":>10s} {"speed-up":>9s} {"ms/spectrum":>12s} {"identical":>10s}')
    for n, result, rate, speedup, median, same in summary:
        if rate is None:
            print(f'{n:3d}  {result}')
        else:
            print(f'{n:3d}  {result:28s} {rate:10.1f} {speedup:9.2f} {median * 1e3:12.2f} {str(same):>10s}')


if __name__ == '__main__':
    main()
