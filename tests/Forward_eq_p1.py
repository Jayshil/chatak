import os
import numpy as np
import matplotlib.pyplot as plt
from chatak import load, utils

# ---------------------------------------------------------
#                  Forward modeling
#    Equilibrium chemistry: pRT's table (easychem) and FastChem
#    (direct, grid, and a reduced network), plus hybrid chemistry
#    (free SO2 on top of equilibrium chemistry).
#    FastChem needs FASTCHEM_INPUT_PATH (FastChem's input/ folder).
# ---------------------------------------------------------

## The guard is needed because the FastChem grid is computed with multiprocessing.
if __name__ == '__main__':
    os.environ.setdefault('FASTCHEM_INPUT_PATH', os.path.expanduser('~/FastChem/input'))
    pout = os.getcwd() + '/Analysis/Forward_eq_M1'

    rprs, rst, mp = 0.01460, 1.258, 3.55

    def priors(extra=None):
        extra = {} if extra is None else extra
        pars = ['isotemp', 'rprs', 'mp', 'refP', 'rst', 'logZ', 'CtoO'] + list(extra.keys())
        hypers = [1375, rprs, mp, 1e-3, rst, 1.0, 0.55] + list(extra.values())
        return utils.generate_priors(pars, ['fixed'] * len(pars), hypers)

    cases = {
        'pRT table (easychem)':     dict(chemistry='easychem'),
        'FastChem direct':          dict(chemistry='fastchem'),
        'FastChem grid':            dict(chemistry='fastchem', chemistry_settings={'mode': 'grid', 'grid_logZ': [0.5, 1.5, 6],
                                                                                   'grid_CtoO': [0.4, 0.7, 7], 'grid_nthreads': 4}),
        'FastChem H/He/C/N/O':      dict(chemistry='fastchem', chemistry_settings={'elements': ['H', 'He', 'C', 'N', 'O']}),
        'FastChem + free SO2':      dict(chemistry='fastchem', petit_vmr=True, extra={'line-logSO2': -5.}),
        'FastChem, quench at 1 bar': dict(chemistry='fastchem', extra={'logPquench': 0.}),
    }

    fig, axs = plt.subplots(2, 1, figsize=(15, 9))
    for i, (label, kw) in enumerate(cases.items()):
        extra = kw.pop('extra', None)
        data = load(priors=priors(extra), pout=pout + f'/case{i}', mode='forward-transmission', pressure_range=[-8, 3],
                    rayleigh_species=['H2', 'He'], cia=['H2--H2', 'H2--He'], wavelength_range=[0.6, 5.5], resolution='c-k',
                    line_species=['H2O', 'CO', 'CO2', 'CH4'], **kw)
        wave, spectrum = data.generate_forward_models(save=True)     # also saves case<i>/forward_abundances.txt
        axs[0].plot(wave, spectrum, lw=0.8, label=label)

        header = open(pout + f'/case{i}/forward_abundances.txt').readline().split()[1:]
        profiles = np.loadtxt(pout + f'/case{i}/forward_abundances.txt')
        for species, ls in [('H2O', '-'), ('CH4', '--')]:
            axs[1].plot(profiles[:, header.index('VMR_' + species)], profiles[:, 0], ls, color=f'C{i}', lw=0.8,
                        label=f'{species}, {label}')

    axs[0].set_xlabel(r'Wavelength [$\mu$m]')
    axs[0].set_ylabel('Transit Depth [ppm]')
    axs[0].legend(fontsize=8)
    axs[1].set_xscale('log')
    axs[1].set_yscale('log')
    axs[1].invert_yaxis()
    axs[1].set_xlabel('VMR')
    axs[1].set_ylabel('Pressure [bar]')
    axs[1].legend(fontsize=6, ncol=3)
    plt.savefig(pout + '/forward_models.png', dpi=150)
    plt.show()
