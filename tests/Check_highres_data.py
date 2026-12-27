"""Check of the high-resolution data container (chatak/highres.py) with the WASP-77 A b IGRINS data that come with BeAR
(<BEAR_PATH>/WASP-77Ab_highres/WASP-77Ab_IGRINS_em.dat; 44 orders, 79 exposures). Takes a few seconds, no opacities needed.

    1. chatak's PCA of the raw fluxes gives the time patterns in the file (all orders);
    2. the filtered data are those of BeAR's own steps (HighResObservation::initFiltering), written out here: the
       projection with the file's patterns and a constant, and a quadratic polynomial subtracted from each exposure;
    3. a figure of one order: data, background, and filtered data (Analysis/HighResData/).

Environment: BEAR_PATH.
"""
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))


def main():
    from chatak import HighResData, plots
    out = os.path.join(HERE, 'Analysis', 'HighResData')
    os.makedirs(out, exist_ok=True)
    path = os.path.join(os.path.expanduser(os.environ['BEAR_PATH']), 'WASP-77Ab_highres', 'WASP-77Ab_IGRINS_em.dat')
    t0 = time.time()
    raw = HighResData.from_bear_file(path, mode='occultations', normalise=False)
    lines = [f'{raw!r}', f'read in {time.time() - t0:.1f} s']

    ## 1. smallest cosine of the principal angles between the two sets of patterns (1: the same space)
    raw.filter(method='pca', n_components=4, subtract_mean=False)
    cosines = [ np.linalg.svd(np.linalg.qr(u[:, :4])[0].T @ np.linalg.qr(v)[0], compute_uv=False)[-1]
                for u, v in zip(raw.basis, raw.file_basis) ]
    lines.append(f'1. PCA vs patterns in the file: smallest cosine {min(cosines):.9f} (order {int(np.argmin(cosines))})')

    ## 2. BeAR's steps
    raw.filter(method='basis', basis=raw.file_basis, row_degree=2)
    worst = 0.
    for k in range(raw.n_orders):
        n = raw.n_pixels[k]
        D, U = raw.flux[k][:, :n], np.column_stack([raw.file_basis[k], np.ones(raw.n_exposures)])
        R = D - U @ np.linalg.inv(U.T @ U) @ U.T @ D
        x = np.arange(n) - 0.5 * ( n - 1 )
        R = R - np.array([ np.polyval(np.polyfit(x / n, r, 2), x / n) for r in R ])
        worst = max(worst, np.max(np.abs(R - raw.filtered[k][:, :n])) / np.std(R))
    lines.append(f"2. filtered data vs BeAR's steps: largest difference {worst:.1e} of the rms of the order")

    ## 3. as chatak would use them
    night = HighResData.from_bear_file(path, mode='occultations', name='IGRINS')
    night.mask(min_transmission=0.3, edges=20, outliers=10)
    t0 = time.time()
    night.filter(n_components=4)
    seconds = time.time() - t0
    t0 = time.time()
    night.process(np.full(night.flux.shape, 1e-4))
    lines.append(f'3. {night!r}\n   filter {seconds:.2f} s, process {time.time() - t0:.2f} s')
    used = [ np.mean(night.good[k, :night.n_pixels[k]]) for k in range(night.n_orders) ]
    lines.append('   fraction of pixels used per order: ' + ' '.join(f'{u:.2f}' for u in used))
    for name, data in (("the file's patterns", raw), ('chatak with outliers masked', night)):
        removed = { k: np.diag(data.projection(k)) for k in data.orders }
        worst_orders = sorted(removed, key=lambda k: -removed[k].max())[:3]
        lines.append(f'   largest fraction of an exposure removed, {name}: ' + ', '.join(
            f'{removed[k].max():.2f} (order {k}, exposure {int(np.argmax(removed[k]))})' for k in worst_orders))
    rms = [ np.std(night.filtered[k][:, night.good[k]]) if night.good[k].any() else np.nan for k in range(night.n_orders) ]
    lines.append('   rms of the filtered data per order (%): ' + ' '.join(f'{100 * r:.2f}' for r in rms))
    text = '\n'.join(lines)
    print(text)
    with open(os.path.join(out, 'summary.txt'), 'w') as f:
        f.write(text + '\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with plt.rc_context(plots.STYLE if hasattr(plots, 'STYLE') else {}):
        k = int(np.argmin(np.abs(np.nanmean(night.wavelength, axis=1) - 2.32)))
        fig, axes = plt.subplots(4, 1, figsize=(9, 8), sharex=True, constrained_layout=True)
        w, use = night.wavelength[k], night.good[k]
        ok = np.isfinite(w)
        axes[0].plot(w[ok], night.transmission(k)[ok], color='k', lw=0.6)
        axes[0].plot(w[ok & ~use], night.transmission(k)[ok & ~use], '.', color='#c1121f', ms=3, label='masked')
        axes[0].axhline(0.3, color='0.5', ls='--', lw=0.8)
        axes[0].set_ylabel('Mean / continuum')
        axes[0].legend(loc='lower left')
        for ax, X, name in zip(axes[1:], (night.flux[k], night.background[k], night.filtered[k]),
                               ('Data', r'Background $\hat{S}$', 'Filtered')):
            X = np.where(use, X, np.nan)[:, ok]
            lo, hi = np.nanpercentile(X, [2, 98])
            im = ax.pcolormesh(w[ok], np.arange(night.n_exposures), X, vmin=lo, vmax=hi, cmap='viridis', rasterized=True)
            ax.set_ylabel(f'{name}\nexposure')
            fig.colorbar(im, ax=ax, pad=0.01)
        axes[-1].set_xlabel(r'Wavelength [$\mu$m]')
        axes[0].set_title(f'WASP-77 A b, IGRINS, order {k}')
        fig.savefig(os.path.join(out, 'order.png'), dpi=130)
    if min(cosines) < 0.999 or worst > 1e-6:
        sys.exit('FAILED')


if __name__ == '__main__':
    main()
