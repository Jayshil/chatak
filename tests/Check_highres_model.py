"""Check of the high-resolution model and likelihood (chatak/highres_model.py) with the WASP-77 A b IGRINS data that come with
BeAR (dayside emission): one forward model close to the published atmosphere (Line et al. 2021: H2O and CO, no thermal
inversion) is compared with the data at many velocities. No retrieval.

    1. forward run with chatak.load(..., highres=...).generate_highres_models();
    2. map of the log-likelihood in Kp and dv: the planet must appear near the published Kp = 192 km/s (figure map_<code>.png
       in Analysis/HighResModel/);
    3. numpy against numba, and the time per likelihood;
    4. dependence on the model resolution (--resolution-check).

Example:
    python Check_highres_model.py --code petit
    python Check_highres_model.py --code bear

Environment: BEAR_PATH (data), and for --code bear also BEAR_MOLECULE_PATH, BEAR_CIA_PATH, BEAR_OPACITY_FOLDERS (see
cluster/bear_env.sh). The star is the PHOENIX spectrum that comes with the data (bear), or petitRADTRANS' (petit).
"""
import argparse
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..'), HERE]

from Retrieval_bear_injection import opacity_settings

KP, TEFF = 192., 5605.
KPS, DVS = np.arange(122., 263., 10.), np.arange(-105., 106., 3.)          # the map
## Close to Line et al. (2021); the temperature falls from ~2300 K at 10 bar to ~1400 K at the top
VALUES = {'line-logH2O': -3.9, 'line-logCO': -3.8, 'Tint': 200., 'Teq': 1750., 'kappaIR': 0.02, 'gamma': 0.1,
          'surfgrav': 10.**3.474, 'rprs': 0.130202, 'rst': 0.91, 'refP': 0.1, 'Kp': KP, 'dv': 0., 'vrot': 4.5}


def stellar_grid(folder, path):
    ## BeAR's stellar grid format with the one spectrum that comes with the data
    os.makedirs(folder, exist_ok=True)
    w, f = np.loadtxt(path, unpack=True)
    use = ( w > 1.3 ) & ( w < 2.7 )
    w[use].astype(np.float32).tofile(os.path.join(folder, 'wavelengths.bin'))
    f[use].astype(np.float32).tofile(os.path.join(folder, 'spectrum.bin'))
    with open(os.path.join(folder, 'grid_parameters.dat'), 'w') as g:
        g.write(f'{TEFF}\n4.33\n0.0\nwavelengths.bin\n{TEFF} 4.33 0.0 spectrum.bin\n')
    return folder


def forward(args, night, out, resolution=None):
    from chatak import load
    from chatak.highres_model import HighResModel
    priors = { name: {'distribution': 'fixed', 'hyperparameters': value} for name, value in VALUES.items() }
    settings, cia = {}, True
    if args.code == 'bear':
        opacities, cia = opacity_settings()
        star = stellar_grid(os.path.join(out, 'star'), os.path.join(os.path.dirname(args.data), 'PHOENIX_5605_4.33_bear.dat'))
        settings = dict(bear_settings=dict(opacities, use_gpu=args.gpu, stellar_grid=star, star_logg=4.33, star_metallicity=0.))
        if resolution is not None:
            settings['resolution'] = resolution
    elif resolution is not None:
        settings['lbl_line_sampling'] = int(round(1e6 / resolution))
    ## The range that the whole map needs (the default is that of the Kp and dv of the forward run)
    lo, hi = HighResModel(night).wavelength_range(Kp=(KPS[0], KPS[-1]), dv=(DVS[0], DVS[-1]), vrot=VALUES['vrot'])
    return load(wavelength_range=[lo * ( 1. - 1e-4 ), hi * ( 1. + 1e-4 )], mode='forward-occultations', priors=priors, pout=os.path.join(out, args.code), code=args.code,
                petit_vmr=True, highres={'IGRINS': night}, star_effective_temperature=TEFF, pressure_range=[-6, 2],
                filling_species={'H2': 0.85, 'He': 0.15}, cia=['H2--H2', 'H2--He'] if cia else [], **settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--code', choices=['petit', 'bear'], default='petit')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--resolution-check', action='store_true')
    args = parser.parse_args()
    import warnings
    from chatak import HighResData, model
    from chatak.highres_model import HighResModel
    out = os.path.join(HERE, 'Analysis', 'HighResModel')
    os.makedirs(out, exist_ok=True)
    args.data = os.path.join(os.path.expanduser(os.environ['BEAR_PATH']), 'WASP-77Ab_highres', 'WASP-77Ab_IGRINS_em.dat')
    night = HighResData.from_bear_file(args.data, mode='occultations', name='IGRINS')
    night.mask(min_transmission=0.3, edges=20, outliers=10).filter(n_components=4)
    lines = [f'{args.code}: {night!r}']

    ## 1. the spectrum, and all outputs of the forward run
    data = forward(args, night, out)
    t0 = time.time()
    result = data.generate_highres_models()['IGRINS']
    lines.append(f'1. forward run {time.time() - t0:.1f} s; range {data.wavelength_range[0]:.4f}-{data.wavelength_range[1]:.4f} micron; lnL at Kp = {KP}, dv = 0: '
                 f'{result["loglike"]:.2f}; planet signal {1e6 * np.std(result["filtered"][night.flux != 0]):.1f} ppm rms after the filter')
    m = model(data)
    m.generate_forward_models({ name: value for name, value in VALUES.items() }, rebin=False)
    spectrum = m._highres_spectrum('FORWARD')
    np.save(os.path.join(out, f'spectrum_{args.code}.npy'), np.array(spectrum))
    wavelength, depth, star = spectrum
    hr = data.highres_models['IGRINS']

    ## 2. map
    Kps, dvs = KPS, DVS
    t0 = time.time()
    sums = [ [ hr.sums(wavelength, depth, Kp, dv, vrot=4.5, star_flux=star) for dv in dvs ] for Kp in Kps ]
    seconds = ( time.time() - t0 ) / ( Kps.size * dvs.size )
    maps = {}
    for name, scale in (('1', 1.), ('maximised', None)):
        L = np.array([ [ np.sum(hr.loglike_from_sums(*s, scale)) for s in row ] for row in sums ])
        i, j = np.unravel_index(np.argmax(L), L.shape)
        away = np.abs(Kps[:, None] - Kps[i]) + 4. * np.abs(dvs - dvs[j]) > 60.
        lines.append(f'2. line scale {name}: best lnL {L[i, j]:.1f} at Kp = {Kps[i]:.0f}, dv = {dvs[j]:.0f} km/s; elsewhere '
                     f'{np.mean(L[away]):.1f} +- {np.std(L[away]):.1f}, highest {np.max(L[away]):.1f}')
        maps[name] = L
    scales = np.linspace(-1., 4., 501)
    i, j = np.unravel_index(np.argmax(maps['1']), maps['1'].shape)
    profile = np.array([ np.sum(hr.loglike_from_sums(*sums[i][j], a)) for a in scales ])
    inside = profile > profile.max() - 0.5
    lines.append(f'   best line scale there: {scales[np.argmax(profile)]:.2f} ({scales[inside][0]:.2f} to {scales[inside][-1]:.2f}), '
                 f'lnL {profile.max():.1f}')
    np.savez(os.path.join(out, f'map_{args.code}.npz'), Kp=Kps, dv=dvs, **{ 'scale_' + k: v for k, v in maps.items() })

    ## Detection statistic sum(f G) / sqrt(sum(G^2)), in units of its error: 0 +- 1 far from the velocity of the planet, if
    ## the noise of the filtered data is white
    z = np.array([ [ np.sum(hr.n_pixels[:, None] / hr.chi2_null * c) / np.sqrt(np.sum(hr.n_pixels[:, None] / hr.chi2_null * p))
                     for c, p in row ] for row in sums ])
    ## Away from the diagonal ridge of the planet (Kp and dv partly compensate each other)
    away = np.abs(dvs - dvs[j] + ( Kps[:, None] - Kps[i] ) * np.mean(np.sin(2. * np.pi * night.phase))) > 60.
    away &= np.abs(Kps[:, None] - Kps[i]) <= 30.
    lines.append(f'   detection: {z[i, j]:.1f} at the planet; mean {np.mean(z[away]):.1f} and scatter {np.std(z[away]):.2f} more '
                 'than 60 km/s from it')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from chatak import plots
    with plt.rc_context(getattr(plots, 'STYLE', {})):
        fig, ax = plt.subplots(figsize=(7., 4.5), layout='constrained')
        image = ax.pcolormesh(dvs, Kps, z, cmap='viridis', shading='nearest', rasterized=True)
        ax.axhline(KP, color='white', lw=0.8, ls='--')
        ax.set_xlabel(r'$\Delta v$ (km s$^{-1}$)')
        ax.set_ylabel(r'$K_{\rm p}$ (km s$^{-1}$)')
        ax.set_title(f'WASP-77 A b, IGRINS: H$_2$O + CO model ({args.code}); dashed: published $K_{{\\rm p}}$', fontsize=11)
        fig.colorbar(image, label='Detection statistic')
        fig.savefig(os.path.join(out, f'map_{args.code}.png'), dpi=150)

    ## 3. the two implementations, and what the level of the planet signal does
    slow = HighResModel(night, backend='numpy')
    values = dict(Kp=Kps[i], dv=dvs[j], vrot=4.5, star_flux=star)
    a = slow.loglike(wavelength, depth, **values)
    t0 = time.time()
    a = slow.loglike(wavelength, depth, **values)
    lines.append(f'3. numpy - numba: {a - hr.loglike(wavelength, depth, **values):.1e}; time per likelihood (without the '
                 f'forward model): numba {1e3 * seconds:.0f} ms, numpy {1e3 * ( time.time() - t0 ):.0f} ms')
    night.filter_settings['remove_level'] = False
    kept = HighResModel(night).loglike(wavelength, depth, **values)
    night.filter_settings['remove_level'] = True
    lines.append(f'   lnL if the level of the planet signal is kept, as in BeAR: {kept:.1f}')

    ## 4. resolution
    if args.resolution_check:
        for resolution in ((125000, 500000)):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                d = forward(args, night, out, resolution)
                m = model(d)
                m.generate_forward_models(dict(VALUES), rebin=False)
                w, y, s = m._highres_spectrum('FORWARD')
                lines.append(f'4. R = {resolution}: lnL {d.highres_models["IGRINS"].loglike(w, y, **dict(values, star_flux=s)):.2f}'
                             f' (R = 250000: {hr.loglike(wavelength, depth, **values):.2f})')
    print('\n'.join(lines))
    with open(os.path.join(out, f'summary_{args.code}.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
