#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 02 May 2024
Copyright CNRS
@author: david.coulette@ens-lyon.fr
"""

import numpy as np
import sympy as sp
import scipy as sc
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import h5py
import os
import sys
import io
import glob
import json
import fluxmodelgen as fgen
import mimicsmodels 
import pickle
import multiprocessing

from common_garden_dement_data import get_montpellier_garden_temperature, get_montpellier_garden_lit_mic_dec, get_montpellier_garden_flignin_c

# small classes to load parameters and equilibria stored in hdf5 files using the fotran code by YP. 
class MimicsParams:
    def __init__(self,fname):
        self.data = {}
        shapes = {}
        with h5py.File(fname,'r') as f:
            for k,d in f.items():
                _tmp = np.empty_like(d)
                _tmp[()] = d[()]
                self.data[k] = _tmp
                shapes[k]=_tmp.shape
        self.shape = set(shapes.values())
        assert(len(self.shape) == 1)
        self.shape = list(self.shape)[0]
        self.nlayers,self.nsites = self.shape
    def get_params(self,depth,site):
        res = {k:d[depth,site] for k,d in self.data.items()}
        return res

class ValidationData:
    def __init__(self,filename_prof,filename_params):
        self.filenames_prof = filename_prof
        self.filenames_params = filename_params
        self.data_prof = pd.read_csv(filename_prof,header=0,skiprows=[1,2],sep='\t')
        self.data_params = pd.read_csv(filename_params,header=0,skiprows=[2,],sep=r'\s+')
        self.opt_params = pd.read_csv(filename_params,header=None,skiprows=[0,1],sep=r'\s+')



def get_mimics_params(xopt=None,fmetave=0.65):
    """
    Generates : 
    - a dictonnary for constant in time parameters
    - a unified utility function returning time-varying parameters as a function of t

    Both are built from a collection of various functions. Time dependency
    is detected using function signatures (any function having t in its signature
    is assumed time-dependent)
    """
    import inspect
    if (xopt is None):
        xopt = np.ones((5,))

    # common metaparameters
    #xav = xopt(1); xak= xopt(2); xdesorp = xopt(3); xbeta=xopt(4)
    # print(xopt)
    # print(xopt.shape)
    xav,xak,xdesorp,xbeta,xdiffsoc = tuple(v for v in xopt)
    # xav = xopt[0] # xopt(1)
    # xdiffsoc = xopt[4]#xdiffsoc=xopt(5)
    clay = 0.2
    # fmetave =  0.65   # xbeta=1.0
    fcnpp=800.0 #
    # constant parameters
    # from routine vmic_param_constant
    # produces 
    #Q1=4,Q2=4  (used for Q1x, Q2x)
    # fs=0.05,fm=0.05
    # sdepth, fracroot,diffsocx

    mtp_temps = get_montpellier_garden_temperature()
    max_day = mtp_temps.shape[0]-1
    def get_temp(t):
        iday = min(int(t) // 24,max_day)
        temp = mtp_temps[iday]
        return temp

    def get_vmic_const_params():
        res = {
            'fs': 0.05,
            'fm': 0.05,
            "Q1":4.0,
            "Q2":4.0,
        }
        return res
    
    # from routine mget  (possibly time dependant, but actually constant)
    def get_mge_params():
        res = {
        'mgeR1':0.55,
        'mgeR2':0.25,
        'mgeR3':0.55,
        'mgeK1':0.75,
        'mgeK2':0.35,
        'mgeK3':0.35, #0.75,
        }
        return res
    # from routine bgc_fractions
    # produces Im,Is,(aka cinputm,cinputs), fractions f{r,k}2{p,a,c}x
    # also produces C:N input ratios which are not directly used.
    def get_bgcfr_params(
                         # clay=1.0,
                         # fmetave=1.0
                        ):

        fmicsom1=0.432
        fmicsom2=0.098
        fmicsom3=10.56
        fmicsom4=29.78
        fmicsom5=2.61        
        res = {
        'Im':0.0,
        'Is':0.0,
        'fr2p':fmicsom1 * 0.30 * np.exp(1.3*clay),
        'fk2p':fmicsom2 * 0.20 * np.exp(0.8*clay),
        }
        #
        res['fr2c'] = min(1.0-res['fr2p'], fmicsom3 * 0.10 * np.exp(-fmicsom5 * fmetave))
        res['fk2c'] = min(1.0-res['fk2p'], fmicsom4 * 0.30 * np.exp(-fmicsom5 * fmetave))
        #
        res['fr2a'] = 1.0-res['fr2p']-res['fr2c']
        res['fk2a'] = 1.0-res['fk2p']-res['fk2c']
        return res
    #
    # form subroutine turnovert
    # produces : 
    #tvmic{R,K} from fncpp,xtv=100,fmetave
    # betamic{R,K} from xbeta
    def get_turnover_params(
                            # xbeta=1.0,
                            # fcnpp=1.0,
                            # fmetave=1.0,
                            ):
        # xbeta = 1.0
        # fcnpp = 1.0
        # fmetave = 1.0
        xtv = 100.0
        tvref = np.sqrt(fcnpp/xtv)
        tvref = max(0.6,min(1.3,tvref)) # 0.8-1.2 based on Wieder et al., 2015    
        betamic = 1.0
        res = {
        'tvmicR':0.00052 * tvref * np.exp(0.3 * fmetave) ,
        'tvmicK':0.00024 * tvref * np.exp(0.1 * fmetave),
        'betamicR':betamic*xbeta,
        'betamicK':betamic*xbeta,
        }
        return res
    # subroutine desorpt
    # produces desorp as a function of "xdesorp" and "clay"
    def get_desorp_params(
                          # xdesorp=1.0,
                          # clay=1.0
                         ):
        # xdesorp=1.0
        res = {
        'desorp':xdesorp * (1.5e-5) * np.exp(-1.5*clay)
        }
        return res
    # from subroutine Kmt
    # produces : K1,K2,K3,J1,J2,J3
    # they are used to produce K1x,....
    def get_K_params(t
                    # xak=1.0,
                     # clay = 1.0,
                     # tavg  = 1.0
                    ):
        tavg = get_temp(t)
        # xak=1.0
        sk =0.017
        skx=0.027
        ak = 10.0
        bk = 3.19
        xk1 =8.0
        xk2 =2.0
        xk3 =4.0
        xj1 =2.0
        xj2 =4.0
        xj3 =6.0
        xkclay = 1.0/np.exp(-2.0*np.sqrt(clay))
        km = xak * ak * np.exp(sk * tavg + bk)  # arhenius-like
        kmx = xak * ak * np.exp(skx * tavg + bk)
        res = {
        'K1':km/xk1,
        'K2':kmx/xk2,
        'K3':km*xkclay/xk3,
        'J1':km/xj1,
        'J2':kmx/xj2,
        'J3':km*xkclay/xj3,
        }
        return res
    #
    
    # from subroutine Vmaxt
    # produces V1,V2,V3,W1,W2,W3
    def get_V_params(t
                     # xav=1.0,
                     # tavg=1.0
                    ):
        
        tavg = get_temp(t)
        sv = 0.063
        av = 8.0e-6
        bv = 5.47
        xv1= 10.0
        xv2= 2.0
        xv3= 10.0
        xw1= 3.0
        xw2= 3.0
        xw3= 2.0
        delt = 1.0 # the timescale should no be there... 
        vmax = xav * av * np.exp(sv*tavg+ bv) * delt
        res = {
        'V1':xv1*vmax,
        'V2':xv2*vmax,
        'V3':xv3*vmax,
        'W1':xw1*vmax,
        'W2':xw2*vmax,
        'W3':xw3*vmax,
        }
        return res
    
    src_funcs = {
        'vmic_param_constant':get_vmic_const_params,
        'mget':get_mge_params,
        'bgcfr':get_bgcfr_params,
        'turnover':get_turnover_params,
        'desorp':get_desorp_params,
        'Kmt':get_K_params,
        'Vmt':get_V_params,
    }
    
    cfuncs_l = []
    vfuncs_l = []
    for k,f in src_funcs.items():
        if ('t' in inspect.signature(f).parameters.keys()):
            vfuncs_l.append(k)
        else:
            cfuncs_l.append(k)
    cparams = {}
    for k in cfuncs_l:
        r = src_funcs[k]()
        for kk,d in r.items():
            cparams[kk] = d
    vparams_l = []
    for k in vfuncs_l:
        r = src_funcs[k](0)
        for kk,d in r.items():
            vparams_l.append(kk)
    # print('constant params ({})'.format(len(cparams)))
    # print(list(cparams.keys()))
    # print('variable params ({})'.format(len(vparams_l)))
    # print(vparams_l)
    
    def get_vparam_func(t):
        res = {}
        for kf in vfuncs_l:
            r = src_funcs[kf](t)
            for k,d in r.items():
                res[k] = d
        return res
    return cparams, get_vparam_func, get_temp





def get_decay_db(emod,opt_p,with_full_sol=False):
    cparams,vp_func, temp_func = get_mimics_params(opt_p)
    pool_order = ['LITm','LITs','MICr','MICk','SOCp','SOCc','SOCa','Sm','Ss','CO2']
    f,df,X,vlist,p2vred,fraw,dfraw = emod.get_model_funcs(const_params=cparams,
                                                          pool_order=pool_order,
                                                          # only_active=True,
                                                          vpar_func=vp_func,
                                                         )
    ndays = 529
    nhours = ndays*24
    htimes = np.array(range(nhours))
    ystart = np.zeros(len(vlist))
    # scal = 1.0 / (96*96)
    scal = 1.0 / (32*32)
    res = {}
    if (with_full_sol):
        res_sol={}
    for k in list(cg_sub_dat.keys()):
        sel_sub,sel_mic = cg_sub_dat[k],cg_mic_dat[k]
        ystart = np.zeros(len(vlist))
        ystart[0] = sel_sub['LITm']['init'] *scal
        ystart[1] = sel_sub['LITs']['init'] *scal
        ystart[2] = sel_mic['MICr']['init'] *scal
        ystart[3] = sel_mic['MICk']['init'] *scal
        ystart[6] = sel_sub['SOCa']['init'] *scal
        
        y = sc.integrate.odeint(func=f,y0=ystart,t=htimes,
                                Dfun=df
                               )
    
        res[k] = {
            'LITm':{'init':ystart[0],'end':y[-1,0]},
            'LITs':{'init':ystart[1],'end':y[-1,1]},
            'MICr':{'init':ystart[2],'end':y[-1,2]},
            'MICk':{'init':ystart[3],'end':y[-1,3]},
            'SOCa':{'init':ystart[6],'end':y[-1,6]},
        }
        if (with_full_sol):
            res_sol[k] = (htimes,p2vred,y)
    if (with_full_sol):
        return res,res_sol
    else:
        return res
##############################################################################

def get_decay_db_with_flignin(emod,opt_p,with_full_sol=False):
    mtpl_flignin = get_montpellier_garden_flignin_c()
    def flignin_to_fmet(fl):
        # res = [max(0,1.0*(0.85-0.013*fl*xcnleaf)) for xcnleaf in [35,60]]
        xcnleaf = 35
        res = max(0,1.0*(0.85-0.013*fl*xcnleaf))
        return res
    mtpl_fmetave = {k:flignin_to_fmet(d) for k,d in mtpl_flignin.items()}
    pool_order = ['LITm','LITs','MICr','MICk','SOCp','SOCc','SOCa','Sm','Ss','CO2']
    ndays = 529
    nhours = ndays*24
    htimes = np.array(range(nhours))
    # scal = 1.0 / (96*96)
    scal = 1.0 / (32*32)
    res = {}
    if (with_full_sol):
        res_sol={}
    for k in list(cg_sub_dat.keys()):
        #
        kk = k.split('_')[0]
        cparams,vp_func, temp_func = get_mimics_params(opt_p,fmetave=mtpl_fmetave[kk])
        f,df,X,vlist,p2vred,fraw,dfraw = emod.get_model_funcs(const_params=cparams,
                                                              pool_order=pool_order,
                                                              # only_active=True,
                                                              vpar_func=vp_func,
                                                             )
        #
        sel_sub,sel_mic = cg_sub_dat[k],cg_mic_dat[k]
        ystart = np.zeros(len(vlist))
        ystart[0] = sel_sub['LITm']['init'] *scal
        ystart[1] = sel_sub['LITs']['init'] *scal
        ystart[2] = sel_mic['MICr']['init'] *scal
        ystart[3] = sel_mic['MICk']['init'] *scal
        ystart[6] = sel_sub['SOCa']['init'] *scal
        
        y = sc.integrate.odeint(func=f,y0=ystart,t=htimes,
                                Dfun=df
                               )
    
        res[k] = {
            'LITm':{'init':ystart[0],'end':y[-1,0]},
            'LITs':{'init':ystart[1],'end':y[-1,1]},
            'MICr':{'init':ystart[2],'end':y[-1,2]},
            'MICk':{'init':ystart[3],'end':y[-1,3]},
            'SOCa':{'init':ystart[6],'end':y[-1,6]},
        }
        if (with_full_sol):
            res_sol[k] = (htimes,p2vred,y)
    if (with_full_sol):
        return res,res_sol
    else:
        return res
########################################################################################

def get_daily_mass_with_flignin(emod, opt_p):
    """
    This function computes the values of the 5 variables (LITm, LITs, MICr, MICk, SOCa)
    over 529 time steps, incorporating flignin to adjust fmetave.
    """
    # Get the flignin content and calculate fmetave
    mtpl_flignin = get_montpellier_garden_flignin_c()
    
    # Convert flignin to fmetave for each location
    def flignin_to_fmet(fl):
        xcnleaf = 35
        res = max(0, 1.0 * (0.85 - 0.013 * fl * xcnleaf))
        return res
    
    # Select the key for the desired site (assuming you have multiple sites)
    # For example, you can use 'site1' or any other identifier for the site you want
    kk = 'site1'
    
    fmetave = flignin_to_fmet(mtpl_flignin[kk])
    
    # Set up the model and parameters with the dynamic fmetave
    cparams, vp_func, temp_func = get_mimics_params(opt_p, fmetave=fmetave)
    pool_order = ['LITm', 'LITs', 'MICr', 'MICk', 'SOCp', 'SOCc', 'SOCa', 'Sm', 'Ss', 'CO2']
    
    # Time steps for 529 days
    ndays = 529
    nhours = ndays * 24
    htimes = np.array(range(nhours))
    
    # Get the model functions
    f, df, X, vlist, p2vred, fraw, dfraw = emod.get_model_funcs(const_params=cparams,
                                                                pool_order=pool_order,
                                                                vpar_func=vp_func)

    # Initialize the starting values (you can scale this if needed)
    ystart = np.zeros(len(vlist))

    # Example initialization values (modify if you need to take these from actual data)
    ystart[0] = 1.0  # LITm
    ystart[1] = 1.0  # LITs
    ystart[2] = 1.0  # MICr
    ystart[3] = 1.0  # MICk
    ystart[6] = 1.0  # SOCa

    # Integrate the system over time to get the values of the variables
    y = sc.integrate.odeint(func=f, y0=ystart, t=htimes, Dfun=df)

    # Collect the values over time
    res = {
        'time': htimes,
        'LITm': y[:, 0],
        'LITs': y[:, 1],
        'MICr': y[:, 2],
        'MICk': y[:, 3],
        'SOCa': y[:, 6]
    }

    return res
##############################################################################

def reload_xav_scan_data(dump_dir):
    with open(os.path.join(dump_dir, 'xav_vals.pickle'), 'rb') as f:
        xav_vals = pickle.load(f)
    
    dec_vals = {}
    daily_vals = {}
    
    for iav in xav_vals.keys():
        decay_fpath = os.path.join(dump_dir, 'decay_{:04d}.pickle'.format(iav))
        daily_fpath = os.path.join(dump_dir, 'daily_{:04d}.pickle'.format(iav))
        
        if os.path.exists(decay_fpath):  # Check if the file exists
            with open(decay_fpath,'rb') as f:
                dec_vals[iav] = pickle.load(f)
        else:
            print(f"Warning: File {decay_fpath} not found, skipping this iav.")
            continue  # Skip if the file does not exist  
        
        if os.path.exists(daily_fpath):  # Check if the file exists
            with open(daily_fpath,'rb') as f:
                daily_vals[iav] = pickle.load(f)
        else:
            print(f"Warning: File {daily_fpath} not found, skipping this iav.")
            continue  # Skip if the file does not exist

    mimics_dec = {}
    mimics_daily = {}

    for kk, dd in dec_vals.items():
        mimics_dec[kk] = {}
        for k, d in dd.items():
            _m_init = sum(dd['init'] for dd in d.values())
            _m_end = sum(dd['end'] for dd in d.values())
            mimics_dec[kk][k] = (_m_init - _m_end) / _m_init

    for kk, dd in daily_vals.items():
        mimics_daily[kk] = dd  

    return xav_vals, dec_vals, mimics_dec, mimics_daily


if __name__ == "__main__":
    if len(sys.argv) == 3:
        dump_dir = sys.argv[1]
        nb_proc = int(sys.argv[2])
    else:
        print('Required args: dump_dir, number of proc')
        exit()

    os.makedirs(dump_dir, exist_ok=True)
    sim_dir = "./data_yp_noturb/"
    params_files = glob.glob(os.path.join(sim_dir, "mimics_params.hdf5"))
    print(params_files)
    mmparams = MimicsParams(params_files[0])
    fprof = os.path.join(sim_dir, "profile_validation.txt")
    fparams = os.path.join(sim_dir, "params1.txt")
    vdat = ValidationData(fprof, fparams)
    cg_mic_dat, cg_sub_dat, CNP_dat, cg_ref_dec = get_montpellier_garden_lit_mic_dec('./data_common_garden_dement/')

    flux_desc = mimicsmodels.mimics_fluxes['kinetics1']
    emod = fgen.EDOFluxModel(flux_desc)

    def task_func(t):
        iav, xav = t
        print('Task {}'.format(t), flush=True)
        opt_p = np.copy(vdat.opt_params.values[0])
        opt_p[0] = xav
        
        # Get decay rates with flignin
        decay_res = get_decay_db_with_flignin(emod, opt_p, with_full_sol=False)
        
        # Get daily values with flignin
        daily_res = get_daily_mass_with_flignin(emod, opt_p)

        # Save the decay results
        decay_fpath = os.path.join(dump_dir, 'decay_{:04d}.pickle'.format(iav))
        with open(decay_fpath, 'wb') as f:
            pickle.dump(decay_res, f, pickle.HIGHEST_PROTOCOL)

        # Save the daily values results
        daily_fpath = os.path.join(dump_dir, 'daily_{:04d}.pickle'.format(iav))
        with open(daily_fpath, 'wb') as f:
            pickle.dump(daily_res, f, pickle.HIGHEST_PROTOCOL)

    scan_v_fpath = os.path.join(dump_dir, 'xav_vals.pickle')
    xav_arr = np.linspace(1.0e-2, 2e-1, 10 * nb_proc)
    xav_vals = {i: v for i, v in enumerate(xav_arr)}

    print("Starting xav scan", flush=True)
    with open(scan_v_fpath, 'wb') as f:
        pickle.dump(xav_vals, f, pickle.HIGHEST_PROTOCOL)

    tasks_params = list(xav_vals.items())

    with multiprocessing.Pool(nb_proc) as p:
        chk = p.map(task_func, tasks_params)
    

    