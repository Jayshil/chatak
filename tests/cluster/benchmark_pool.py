"""Measure how much faster parallel dynesty runs are with chatak's LikelihoodPool than with a plain multiprocessing.Pool.

With a plain multiprocessing.Pool, dynesty pickles the likelihood with every task; chatak's likelihood carries the whole
model (all pRT opacities, ~200 MB), so every task copies it through a pipe from the main process. LikelihoodPool sends it
to each worker once. This script uses the M1 retrieval setup of Retrieval_p1.py (4 NIRCam instruments, band
integration; free chemistry by default) and measures:

  1. emulated dynesty tasks for the two phases of a dynesty run:
       - early phase: new points are drawn uniformly from the prior, one likelihood call per task (until the sampling
         efficiency drops below 10%, chatak's default);
       - rslice phase: each task runs --likelihoods-per-task likelihood calls (roughly 50-80 with 7 free parameters);
  2. a short dynesty run in the rslice phase (--dynesty-iterations iterations, same random seed) with each pool.
     Use --dynesty-iterations 0 to skip it.

Usage (from the tests/ folder): python cluster/benchmark_pool.py --nthreads 32 [--chemistry fastchem]
The results are also written to Analysis/pool_benchmark_<chemistry>_<nthreads>.txt.
"""
import argparse
import os
import pickle
import time
from glob import glob
import multiprocessing
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # tests/
INSTRUMENTS = ['F322W2', 'F444W', 'F150W2-F322', 'F150W2-F444']
RPRS, RST, MP = 0.01460, 1.258, 3.55


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--nthreads', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', os.environ.get('LSB_DJOB_NUMPROC', 4))),
                        help='sampler processes (default: the cores of the SLURM/LSF job)')
    parser.add_argument('--chemistry', choices=['free', 'easychem', 'fastchem'], default='free')
    parser.add_argument('--likelihoods-per-task', type=int, default=60)
    parser.add_argument('--tasks-per-worker', type=int, default=3)
    parser.add_argument('--dynesty-iterations', type=int, default=100)
    parser.add_argument('--nlive', type=int, default=200)
    parser.add_argument('--seed', type=int, default=1)
    return parser.parse_args()


class Benchmark(object):
    ## Same likelihood as chatak.fit.loglike: parameter vector -> model -> Gaussian log-likelihood.
    def __init__(self, chemistry):
        from chatak import load, model, utils
        wav, dep, err, wb, rf = {}, {}, {}, {}, {}
        for ins in INSTRUMENTS:
            fname = glob(os.path.join(HERE, 'Data', 'M1', f'*{ins.lower()}_R250.txt'))[0]
            wav[ins], dep[ins], err[ins] = np.loadtxt(fname, usecols=(0, 2, 3), unpack=True)
            wb[ins], rf[ins] = np.loadtxt(os.path.join(HERE, 'Data', 'M1', f'JWST_NIRCam.{ins.split("-")[0]}.dat'),
                                          usecols=(0, 1), unpack=True)
            wb[ins] = wb[ins] * 1e-4

        if chemistry == 'free':
            free = {'line-logCO2': ('uniform', [-10., -2.]), 'line-logCH4': ('uniform', [-10., -2.])}
            settings = dict(filling_species={'H2': 37, 'He': 12}, filling_line=[], pressure_range=[-8, 3])
        else:
            free = {'logZ': ('uniform', [-1., 3.]), 'CtoO': ('uniform', [0.1, 1.5])}
            settings = dict(chemistry=chemistry, line_species=['H2O', 'CO', 'CO2', 'CH4'], pressure_range=[-6, 2],
                            cia=['H2--H2', 'H2--He'])
        free.update({'isotemp': ('uniform', [1000., 2000.]), 'refP': ('loguniform', [1e-4, 1e-2])})
        for ins in INSTRUMENTS:
            if ins != 'F444W':
                free['offset_' + ins] = ('uniform', [-100., 100.])

        fixed = {'rprs': RPRS, 'mp': MP, 'rst': RST}
        for ins in INSTRUMENTS:
            fixed['sigma_w_' + ins] = 0.
        fixed['offset_F444W'] = 0.
        names = list(free) + list(fixed)
        priors = utils.generate_priors(names, [free[n][0] if n in free else 'fixed' for n in names],
                                       [free[n][1] if n in free else fixed[n] for n in names])
        pout = os.path.join(HERE, 'Analysis', f'pool_benchmark_{chemistry}')
        self.data = load(wavelength=wav, depth=dep, depth_err=err, wav_band=wb, res_func=rf, priors=priors, pout=pout,
                         mode='transmission', rayleigh_species=['H2', 'He'], resolution='c-k', **settings)
        self.model = model(self.data)
        self.names = list(free)
        self.bounds = [free[n] for n in self.names]
        self.fixed = fixed
        self.transforms = [utils.transform_uniform if d == 'uniform' else utils.transform_loguniform for d, _ in self.bounds]

    def prior_transform(self, cube):
        return np.array([t(u, h) for t, u, (_, h) in zip(self.transforms, cube, self.bounds)])

    def loglike(self, theta):
        params = dict(self.fixed)
        params.update(dict(zip(self.names, theta)))
        self.model.generate(params, True)
        if not self.model.modelOK:
            return -1e101
        value = self.model.get_loglikelihood(params)
        return value if np.isfinite(value) else -1e101


## Emulated dynesty tasks
def task_with_function(args):            # plain Pool: the likelihood is pickled with every task (as dynesty does)
    loglike, theta, k = args
    return [loglike(theta) for _ in range(k)]

def task_cached(args):                   # LikelihoodPool: the likelihood is already in the worker
    from chatak.chatak import cached_loglike
    theta, k = args
    return [cached_loglike(theta) for _ in range(k)]


class PlainPool(object):
    ## The behaviour of chatak before LikelihoodPool: a plain multiprocessing.Pool with the bound likelihood.
    def __init__(self, njobs, loglike, prior_transform):
        self.njobs, self.loglike, self.prior_transform = njobs, loglike, prior_transform
    def __enter__(self):
        self.pool = multiprocessing.Pool(self.njobs)
        return self
    def map(self, F, x):
        return self.pool.map(F, x)
    def __exit__(self, *args):
        self.pool.terminate()
        self.pool.join()


def main():
    args = parse_args()
    from chatak.chatak import LikelihoodPool
    import dynesty

    lines = []
    def report(text):
        print(text, flush=True)
        lines.append(text)

    bench = Benchmark(args.chemistry)
    theta = bench.prior_transform(np.full(len(bench.names), 0.5))
    bench.loglike(theta)
    t0 = time.perf_counter()
    for _ in range(10):
        bench.loglike(theta)
    t_like = ( time.perf_counter() - t0 ) / 10
    t0 = time.perf_counter()
    blob = pickle.dumps(bench.loglike, protocol=pickle.HIGHEST_PROTOCOL)
    t_dump = time.perf_counter() - t0
    report(f'Setup: M1 data, chemistry={args.chemistry}, {len(bench.names)} free parameters, {args.nthreads} workers, '
           f'start method={multiprocessing.get_start_method()}, OMP_NUM_THREADS={os.environ.get("OMP_NUM_THREADS", "unset")}')
    report(f'Serial likelihood: {1e3 * t_like:.1f} ms; pickled likelihood: {len(blob) / 1e6:.0f} MB (pickle.dumps {1e3 * t_dump:.0f} ms)')
    report(f'Ideal parallel throughput: {args.nthreads / t_like:.1f} likelihoods/s')

    ## 1) emulated dynesty tasks: early (uniform) phase with 1 likelihood per task, and rslice phase with k per task
    N = args.nthreads
    ntask = args.tasks_per_worker * N
    phases = (('early phase', 1, 4 * ntask), ('rslice phase', args.likelihoods_per_task, ntask))
    rates = {}
    for label, Pool in (('plain multiprocessing.Pool (old)', PlainPool), ('chatak LikelihoodPool (new)', LikelihoodPool)):
        with Pool(N, bench.loglike, bench.prior_transform) as pool:
            if Pool is PlainPool:
                make = lambda kk, n: [(bench.loglike, theta, kk)] * n
                task = task_with_function
            else:
                make = lambda kk, n: [(theta, kk)] * n
                task = task_cached
            pool.map(task, make(1, N))                         # warm-up
            for phase, k, n in phases:
                t0 = time.perf_counter()
                pool.map(task, make(k, n))
                dt = time.perf_counter() - t0
                rates[label, phase] = n * k / dt
                report(f'[tasks]   {phase:12s} {label:34s}: {n} tasks x {k} likelihoods in {dt:7.1f} s '
                       f'-> {rates[label, phase]:7.1f} likelihoods/s')
    for phase, _, _ in phases:
        report(f'[tasks]   {phase:12s} speed-up: '
               f'{rates["chatak LikelihoodPool (new)", phase] / rates["plain multiprocessing.Pool (old)", phase]:.2f}x')

    ## 2) short dynesty runs with the same seed
    if args.dynesty_iterations > 0:
        rates = {}
        for label, Pool in (('plain multiprocessing.Pool (old)', PlainPool), ('chatak LikelihoodPool (new)', LikelihoodPool)):
            with Pool(N, bench.loglike, bench.prior_transform) as pool:
                ## first_update: start the rslice phase right after the initial live points.
                sampler = dynesty.NestedSampler(pool.loglike, pool.prior_transform, len(bench.names), nlive=args.nlive,
                                                bound='multi', sample='rslice', pool=pool, queue_size=N,
                                                first_update={'min_ncall': args.nlive, 'min_eff': 100.},
                                                rstate=np.random.default_rng(args.seed))
                ## The initial live points are evaluated when the sampler is created: only time (and count) run_nested.
                ncall0 = sampler.ncall
                t0 = time.perf_counter()
                sampler.run_nested(maxiter=args.dynesty_iterations, print_progress=False)
                dt = time.perf_counter() - t0
            ncall = int(sampler.ncall - ncall0)
            rates[label] = ncall / dt
            report(f'[dynesty] {label:34s}: {args.dynesty_iterations} iterations, {ncall} likelihood calls in {dt:7.1f} s '
                   f'-> {rates[label]:7.1f} likelihoods/s')
        report(f'[dynesty] speed-up: {rates["chatak LikelihoodPool (new)"] / rates["plain multiprocessing.Pool (old)"]:.2f}x '
               '(rslice phase; the early phase gains more, see [tasks])')

    path = os.path.join(HERE, 'Analysis', f'pool_benchmark_{args.chemistry}_{N}.txt')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'Results written to {path}')


if __name__ == '__main__':
    main()
