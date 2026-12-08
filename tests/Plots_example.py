import numpy as np
from glob import glob
from chatak import load, utils, ForwardPlots, RetrievalPlots
import os

## Run only in the main process: on macOS, worker processes (parallel dynesty, FastChem grid) re-import this script.
if __name__ == '__main__':
    # ---------------------------------------------------------
    #   1) Forward model plots (H2/He-rich atmosphere, Model 1)
    # ---------------------------------------------------------
    rprs, rst, mp = 0.01460, 1.258, 3.55
    pars = ['line-logCO2', 'line-logCH4', 'isotemp', 'rprs', 'mp', 'refP', 'rst']
    priors = utils.generate_priors(pars, ['fixed'] * len(pars), [np.log10(1000e-6), np.log10(100e-6), 1375, rprs, mp, 1e-3, rst])
    data = load(priors=priors, pout=os.getcwd() + '/Analysis/Forward_M1', mode='forward-transmission', pressure_range=[-8, 3],
                filling_species={'H2': 37, 'He': 12}, rayleigh_species=['H2', 'He'], cia=['H2--H2', 'H2--He'],
                wavelength_range=[0.6, 5.5], resolution='c-k')

    fp = ForwardPlots(data)
    fp.spectrum(R_bin=200, save=True)                                     # transmission (or occultation) spectrum
    fp.atmosphere(save=True)                                              # mixing ratios + temperature profile
    fp.opacity_contributions(R_bin=200, save=True)                        # each opacity source alone
    fp.opacity_contributions(species=['CO2'], mode='removed', R_bin=200)  # spectrum without CO2

    # ---------------------------------------------------------
    #   2) Retrieval plots (re-loads the Retrieval_p1.py fit)
    # ---------------------------------------------------------
    instruments = ['F322W2', 'F444W', 'F150W2-F322', 'F150W2-F444']
    wav, dep, dep_err, wav_band, res_func = {}, {}, {}, {}, {}
    for ins in instruments:
        fname = glob(os.getcwd() + f'/Data/M1/*{ins.lower()}_R250.txt')[0]
        wav[ins], dep[ins], dep_err[ins] = np.loadtxt(fname, usecols=(0, 2, 3), unpack=True)
        wav_band[ins], res_func[ins] = np.loadtxt(os.getcwd() + f'/Data/M1/JWST_NIRCam.{ins.split("-")[0]}.dat', usecols=(0, 1), unpack=True)
        wav_band[ins] = wav_band[ins] * 1e-4   # Angstrom -> micron

    pars = ['line-logCO2', 'line-logCH4', 'isotemp', 'rprs', 'mp', 'refP', 'rst']
    dists = ['uniform', 'uniform', 'uniform', 'fixed', 'fixed', 'loguniform', 'fixed']
    hypers = [[-10., -2.], [-10., -2.], [1000., 2000.], rprs, mp, [1e-4, 1e-2], rst]
    for ins in instruments:
        pars += ['offset_' + ins, 'sigma_w_' + ins]
        dists += ['uniform' if ins != 'F444W' else 'fixed', 'fixed']
        hypers += [[-100, 100] if ins != 'F444W' else 0., 0.]
    priors = utils.generate_priors(pars, dists, hypers)

    data = load(wavelength=wav, depth=dep, depth_err=dep_err, wav_band=wav_band, res_func=res_func, priors=priors,
                pout=os.getcwd() + '/Analysis/Retrieval_M1', mode='transmission', pressure_range=[-8, 3],
                filling_species={'H2': 37, 'He': 12}, rayleigh_species=['H2', 'He'], resolution='c-k')
    res = data.fit(sampler='dynamic_dynesty')    # loads the posteriors if the fit was already done

    ## Models of 200 posterior samples are computed once and cached in pout (plot_models_200.pkl, plot_highres_200.pkl)
    rp = RetrievalPlots(res, nsamples=200)
    rp.full_model(save=True)                              # data + full model (atmosphere + offset + LM + NLM + GP), residuals
    rp.detrended_spectrum(R_bin=300, save=True)           # all instruments in one figure, high-resolution model on top
    rp.detrended_spectrum(one_plot=False, highres=False, quantile_models=False, nrandom=50)   # per instrument, random models
    rp.atmosphere(save=True)                              # mixing ratios + temperature with 68/95% bands
    rp.opacity_contributions(R_bin=250, save=True)        # contributions of the posterior median model, with the data
    rp.corner(save=True)                                  # posterior + derived quantities (mean molecular weight)
    rp.prior_corner(nsamples=5000, save=True)             # prior + the same derived quantities
    # rp.gp(save=True)                                    # for fits with a GP (GP_regressors)
