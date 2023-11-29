#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 21 08:25:19 2023
Copyright CNRS
@author: david.coulette@ens-lyon.fr
"""

import numpy as np

# descriptions of fluxes for the MIMICS model
#
# 2 external sources (Sm,Ss)
# 1 external sink (CO2) pooling all C02 outputs
# 7 active pools (LITs,LITm,MICr,MICk, SOPp,SOCc,SOCa)
# 35 parameters (either constant or time dependant)
mimics_fluxes = {
'kinetics1':  [
    ('Sm', 'LITm', 'Im*(1 - fmx)'),
    ('Ss', 'LITs', 'Is*(1 - fsx)'),
    ('Sm', 'SOCp', 'Im*fmx'),
    ('Ss', 'SOCc', 'Is*fsx'),
    ('LITm', 'MICr', 'LITm*MGER1*MICr*V1x/(K1x + LITm)'),
    ('LITm', 'CO2', 'LITm*MICr*V1x*(1 - MGER1)/(K1x + LITm)'),
    ('LITs', 'MICr', 'LITs*MGER2*MICr*V2x/(K2x + LITs)'),
    ('LITs', 'CO2', 'LITs*MICr*V2x*(1 - MGER2)/(K2x + LITs)'),
    ('SOCa', 'MICr', 'MGER3*MICr*SOCa*V3x/(K3x + SOCa)'),
    ('SOCa', 'CO2', 'MICr*SOCa*V3x*(1 - MGER3)/(K3x + SOCa)'),
    ('LITm', 'MICk', 'LITm*MGEK1*MICk*W1x/(J1x + LITm)'),
    ('LITm', 'CO2', 'LITm*MICk*W1x*(1 - MGEK1)/(J1x + LITm)'),
    ('LITs', 'MICk', 'LITs*MGEK2*MICk*W2x/(J2x + LITs)'),
    ('LITs', 'CO2', 'LITs*MICk*W2x*(1 - MGEK2)/(J2x + LITs)'),
    ('SOCa', 'MICk', 'MGEK3*MICk*SOCa*W3x/(J3x + SOCa)'),
    ('SOCa', 'CO2', 'MICk*SOCa*W3x*(1 - MGEK3)/(J3x + SOCa)'),
    ('MICr', 'SOCp', 'MICr**betamicR*fr2px*tvmicRx'),
    ('MICk', 'SOCp', 'MICk**betamicK*fk2px*tvmicKx'),
    ('MICr', 'SOCc', 'MICr**betamicR*fr2cx*tvmicRx'),
    ('MICk', 'SOCc', 'MICk**betamicK*fk2cx*tvmicKx'),
    ('SOCp', 'SOCa', 'SOCp*desorpx'),
    ('SOCc','SOCa', 'MICk*SOCc*W2x/(J2x*Q2x + SOCc) + MICr*SOCc*V2x/(K2x*Q1x + SOCc)'),
    ('MICr', 'SOCa', 'MICr**betamicR*fr2ax*tvmicRx'),
    ('MICk', 'SOCa', 'MICk**betamicK*fk2ax*tvmicKx')
],
'kinetics2' : [
('Sm', 'LITm', 'Im*(1 - fmx)'),
 ('Ss', 'LITs', 'Is*(1 - fsx)'),
 ('Sm', 'SOCp', 'Im*fmx'),
 ('Ss', 'SOCc', 'Is*fsx'),
 ('LITm', 'MICr', 'LITm*MGER1*MICr*V1x/(K1x + MICr)'),
 ('LITm', 'CO2', 'LITm*MICr*V1x*(1 - MGER1)/(K1x + MICr)'),
 ('LITs', 'MICr', 'LITs*MGER2*MICr*V2x/(K3x + MICr)'),
 ('LITs', 'CO2', 'LITs*MICr*V2x*(1 - MGER2)/(K2x + MICr)'),
 ('SOCa', 'MICr', 'MGER3*MICr*SOCa*V3x/(K3x + MICr)'),
 ('SOCa', 'CO2', 'MICr*SOCa*V3x*(1 - MGER3)/(K3x + MICr)'),
 ('LITm', 'MICk', 'LITm*MGEK1*MICk*W1x/(J1x + LITm)'),
 ('LITm', 'CO2', 'LITm*MICk*W1x*(1 - MGEK1)/(J1x + MICk)'),
 ('LITs', 'MICk', 'LITs*MGEK2*MICk*W2x/(J2x + MICk)'),
 ('LITs', 'CO2', 'LITs*MICk*W2x*(1 - MGEK2)/(J2x + MICk)'),
 ('SOCa', 'MICk', 'MGEK3*MICk*SOCa*W3x/(J3x + MICk)'),
 ('SOCa', 'CO2', 'MICk*SOCa*W3x*(1 - MGEK3)/(J3x + MICk)'),
 ('MICr', 'SOCp', 'MICr**betamicR*fr2px*tvmicRx'),
 ('MICk', 'SOCp', 'MICk**betamicK*fk2px*tvmicKx'),
 ('MICr', 'SOCc', 'MICr**betamicR*fr2cx*tvmicRx'),
 ('MICk', 'SOCc', 'MICk**betamicK*fk2cx*tvmicKx'),
 ('SOCp', 'SOCa', 'SOCp*desorpx'),
 ('SOCc','SOCa', 'MICk*SOCc*W2x/(J2x*Q2x + MICk) + MICr*SOCc*V2x/(K2x*Q1x + MICr)'),
 ('MICr', 'SOCa', 'MICr**betamicR*fr2ax*tvmicRx'),
 ('MICk', 'SOCa', 'MICk**betamicK*fk2ax*tvmicKx')
]
}

# parameter generating function
# values and expressions from metaparameters
# were taken from the MIMICS fortran code module for ORCHIDEE
# some of the parameters are not fixed as they depend on
# modulation factors/input data
# the internal structure was chosen so as to mimic (no pun)
# the subroutines of the fortran code.
def get_mimics_params_orch_impl():
    """
    Return :
    - a dictionnary for constant in time parameters
    - a unified utility function returning time-varying parameters as a function of t

    Both are built from a collection of various functions. Time dependency
    is detected using function signatures (any function having t in its signature
    is assumed time-dependent)
    """
    import inspect

    # constant parameters
    # from routine vmic_param_constant
    # produces
    #Q1=4,Q2=4  (used for Q1x, Q2x)
    # fs=0.05,fm=0.05
    # sdepth, fracroot,diffsocx

    def get_vmic_const_params():
        res = {
            'fsx': 0.05,
            'fmx': 0.05,
            "Q1x":4.0,
            "Q2x":4.0,
        }
        return res

    # from routine mget  (possibly time dependant, but actually constant)
    def get_mge_params():
        res = {
        'MGER1':0.55,
        'MGER2':0.25,
        'MGER3':0.55,
        'MGEK1':0.75,
        'MGEK2':0.35,
        'MGEK3':0.75,
        }
        return res
    # from routine bgc_fractions
    # produces Im,Is,(aka cinputm,cinputs), fractions f{r,k}2{p,a,c}x
    # also produces C:N input ratios which are not directly used.
    def get_bgcfr_params(
                         clay=1.0,
                         fmetave=1.0
                        ):
        fmicsom1=0.432
        fmicsom2=0.098
        fmicsom3=10.56
        fmicsom4=29.78
        fmicsom5=2.61
        res = {
        'Im':1.0,
        'Is':1.0,
        'fr2px':fmicsom1 * 0.30 * np.exp(1.3*clay),
        'fk2px':fmicsom2 * 0.20 * np.exp(0.8*clay),
        }
        #
        res['fr2cx'] = min(1.0-res['fr2px'], fmicsom3 * 0.10 * np.exp(-fmicsom5 * fmetave))
        res['fk2cx'] = min(1.0-res['fk2px'], fmicsom4 * 0.30 * np.exp(-fmicsom5 * fmetave))
        #
        res['fr2ax'] = 1.0-res['fr2px']-res['fr2cx']
        res['fk2ax'] = 1.0-res['fk2px']-res['fk2cx']
        return res
    #
    # form subroutine turnovert
    # produces :
    #tvmic{R,K} from fncpp,xtv=100,fmetave
    # betamic{R,K} from xbeta
    def get_turnover_params(
                            xbeta=1.0,
                            fcnpp=1.0,
                            fmetave=1.0,
                            ):
        xtv = 100.0
        tvref = np.sqrt(fcnpp/xtv)
        tvref = max(0.6,min(1.3,tvref)) # 0.8-1.2 based on Wieder et al., 2015
        betamic = 1.0
        res = {
        'tvmicRx':0.00052 * tvref * np.exp(0.3 * fmetave) ,
        'tvmicKx':0.00024 * tvref * np.exp(0.1 * fmetave),
        'betamicR':betamic*xbeta,
        'betamicK':betamic*xbeta,
        }
        return res
    # subroutine desorpt
    # produces desorp as a function of "xdesorp" and "clay"
    def get_desorp_params(xdesorp=1.0,
                          clay=1.0
                         ):
        res = {
        'desorpx':xdesorp * (1.5e-5) * np.exp(-1.5*clay)
        }
        return res
    # from subroutine Kmt
    # produces : K1,K2,K3,J1,J2,J3
    # they are used to produce K1x,....
    def get_K_params(xak=1.0,
                     clay = 1.0,
                     tavg  = 1.0
                    ):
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
        'K1x':km/xk1,
        'K2x':kmx/xk2,
        'K3x':km*xkclay/xk3,
        'J1x':km/xj1,
        'J2x':kmx/xj2,
        'J3x':km*xkclay/xj3,
        }
        return res
    #

    # from subroutine Vmaxt
    # produces V1,V2,V3,W1,W2,W3
    def get_V_params(
                     xav=1.0,
                     tavg=1.0
                    ):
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
        'V1x':xv1*vmax,
        'V2x':xv2*vmax,
        'V3x':xv3*vmax,
        'W1x':xw1*vmax,
        'W2x':xw2*vmax,
        'W3x':xw3*vmax,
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
    print('constant params ({})'.format(len(cparams)))
    print(list(cparams.keys()))
    print('variable params ({})'.format(len(vparams_l)))
    print(vparams_l)

    def get_vparam_func(t):
        res = {}
        for kf in vfuncs_l:
            r = src_funcs[kf](t)
            for k,d in r.items():
                res[k] = d
        return res
    return cparams, get_vparam_func

# modified version by E. Abs from the orchidee implementation
def get_mimics_params_ea():
    """
    Generates :
    - a dictonnary for constant in time parameters
    - a unified utility function returning time-varying parameters as a function of t

    Both are built from a collection of various functions. Time dependency
    is detected using function signatures (any function having t in its signature
    is assumed time-dependent)
    """

    import inspect
    # constant parameters
    # from routine vmic_param_constant
    # produces
    #Q1=4,Q2=4  (used for Q1x, Q2x)
    # fs=0.05,fm=0.05
    # sdepth, fracroot,diffsocx
    fmetave=1.0
    fcnpp=500
    clay=0.2
    tavg=15

    def get_vmic_const_params():
        res = {
            'fsx': 0.05,
            'fmx': 0.05,
            "Q1x":4.0,
            "Q2x":4.0,
        }
        return res

    # from routine mget  (possibly time dependant, but actually constant)
    def get_mge_params():
        res = {
        'MGER1':0.55,  # MGER1=0.50 in Zhang paper, but 0.55 in mimics fortran.
        'MGER2':0.25,
        'MGER3':0.55,
        'MGEK1':0.75,
        'MGEK2':0.35,
        'MGEK3':0.75,
        }
        return res
    # from routine bgc_fractions
    # produces Im,Is,(aka cinputm,cinputs), fractions f{r,k}2{p,a,c}x
    # also produces C:N input ratios which are not directly used.
    def get_bgcfr_params():
        fmicsom1=0.432
        fmicsom2=0.098
        fmicsom3=10.56
        fmicsom4=29.78
        fmicsom5=2.61
        res = {
        'Im':100000,      # Im et Is regulent l'entree de litiere. Vient des donnees.
        'Is':100000,
        'fr2px':fmicsom1 * 0.30 * np.exp(1.3*clay),
        'fk2px':fmicsom2 * 0.20 * np.exp(0.8*clay),
        }
        #
        res['fr2cx'] = min(1.0-res['fr2px'], fmicsom3 * 0.10 * np.exp(-fmicsom5 * fmetave))
        res['fk2cx'] = min(1.0-res['fk2px'], fmicsom4 * 0.30 * np.exp(-fmicsom5 * fmetave))
        #
        res['fr2ax'] = 1.0-res['fr2px']-res['fr2cx']
        res['fk2ax'] = 1.0-res['fk2px']-res['fk2cx']
        return res
    #
    # form subroutine turnovert
    # produces :
    #tvmic{R,K} from fncpp,xtv=100,fmetave
    # betamic{R,K} from xbeta
    def get_turnover_params(
                            xbeta=1,
                            at=1.0,
                            ):
        xtv = 100.0
        tvref = np.sqrt(fcnpp/xtv)
        tvref = max(0.6,min(1.3,tvref))   # tmod=0.8-1.2 based on Wieder et al., 2015
        betamic = 1
        res = {
        'tvmicRx':0.00052 * tvref * np.exp(0.3 * fmetave) ,   # ca c'est kmic-r
        'tvmicKx':0.00024 * tvref * np.exp(0.1 * fmetave),    # ca c'est kmic-k
        #'tvmicRx':1.4 * tvref * np.exp(0.3 * fmetave) ,        # optimized value by Pierson.
        #'tvmicKx':1.4 * tvref * np.exp(0.1 * fmetave),         # optimized value by Pierson.
        'betamicR':betamic*xbeta,
        'betamicK':betamic*xbeta,
        }
        return res
    # subroutine desorpt
    # produces desorp as a function of "xdesorp" and "clay"
    def get_desorp_params(
                          xdesorp=0.21    # optimized value by Haicheng.
                         ):
        res = {
        'desorpx':xdesorp * (1.5e-5) * np.exp(-1.5*clay)
        }
        return res
    # from subroutine Kmt
    # produces : K1,K2,K3,J1,J2,J3
    # they are used to produce K1x,....
    def get_K_params():
        sk =0.017
        skx=0.027
        #sk = 1              # optimized value by Pierson.
        #skx = 1             # optimized value by Pierson.
        ak = 2.9             # modified by Elsa: instead of default 10. 2.9 is optimized value found by Haicheng.
        bk = 3.19
        #bk = 1.005          # optimized value by Pierson.
        xk1 =8.0
        xk2 =2.0
        xk3 =4.0
        xj1 =2.0
        xj2 =4.0
        xj3 =6.0
        xkclay = 1.0/np.exp(-2.0*np.sqrt(clay))
        km = ak * np.exp(sk * tavg + bk)  # arhenius-like
        kmx = ak * np.exp(skx * tavg + bk)
        res = {
        'K1x':km/xk1,
        'K2x':kmx/xk2,
        'K3x':km*xkclay/xk3,
        'J1x':km/xj1,
        'J2x':kmx/xj2,
        'J3x':km*xkclay/xj3,
        }
        return res
    #

    # from subroutine Vmaxt
    # produces V1,V2,V3,W1,W2,W3
    def get_V_params():
        sv = 0.063
        #sv = 3          # optimized value by Pierson.
        av = 4.24       # modified by Elsa: instead of default 8e-6. 4.24 is optimized value found by Haicheng.
        bv = 5.47
        #bv = 1          # optimized value by Pierson.
        xv1= 10.0
        xv2= 2.0
        xv3= 10.0
        xw1= 3.0
        xw2= 3.0
        xw3= 2.0
        delt = 1.0 # the timescale should no be there...
        vmax = av * np.exp(sv*tavg+ bv) * delt
        res = {
        'V1x':xv1*vmax,
        'V2x':xv2*vmax,
        'V3x':xv3*vmax,
        'W1x':xw1*vmax,
        'W2x':xw2*vmax,
        'W3x':xw3*vmax,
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
    print('constant params ({})'.format(len(cparams)))
    print(list(cparams.keys()))
    print('variable params ({})'.format(len(vparams_l)))
    print(vparams_l)

    def get_vparam_func(t):
        res = {}
        for kf in vfuncs_l:
            r = src_funcs[kf](t)
            for k,d in r.items():
                res[k] = d
        return res
    print(cparams)
    return cparams, get_vparam_func



# test version for dev
# all parameters are constant in time
def get_mimics_params_const_test_imis(
        Is=2.2e-4,
        Im=1.3e-4,
        clay = 0.2, # modulates fr2cx,fk2cx,fr2ax,fk2ax,fr2px,fk2px, and desorp
        fcnpp  = 500, # fixes tvmicRx and tvmicKx (through tvref)
        fmetave = 1.0,
        tavg = 15,
        delt = 1.0, #
        xdesorp=0.21,# optimized value by Haicheng.
        verbose=False
        ):
    """

    Parameters :
    Is,Im : litter inputs
    clay : modulates fr2cx,fk2cx,fr2ax,fk2ax,fr2px,fk2px, and desorp
            (exponential dependency)
    fcnpp : modulates tvmicRx and tvmicKx (through tvref)
    fmetave : modulates fr2cx,fk2cx,fr2ax,fk2ax,fr2px,fk2px,tvmicRx and tvmicKx
            ( exponential dependency)
    tavg : average temperature, modulates MM kinetics (exponential dep)
    Return :
    - a dictionnary for constant in time parameters
    - a unified utility function returning time-varying parameters as a function of t

    Both are built from a collection of various functions. Time dependency
    is detected using function signatures (any function having t in its signature
    is assumed time-dependent)
    """
    import inspect

    # common metaparameters


    # constant parameters
    # from routine vmic_param_constant
    # produces
    #Q1=4,Q2=4  (used for Q1x, Q2x)
    # fs=0.05,fm=0.05
    # sdepth, fracroot,diffsocx

    def get_vmic_const_params():
        res = {
            'fsx': 0.05,
            'fmx': 0.05,
            "Q1x":4.0,
            "Q2x":4.0,
        }
        return res

    # from routine mget  (possibly time dependant, but actually constant)
    def get_mge_params():
        res = {
        'MGER1':0.55,
        'MGER2':0.25,
        'MGER3':0.55,
        'MGEK1':0.75,
        'MGEK2':0.35,
        'MGEK3':0.75,
        }
        return res
    # added by DC : moved cinputs from bgcfr to specific routine
    def get_cinput_params(t):
        res = {
            'Im':Im, # litter input
            'Is':Is, # litter input
        }
        return res
    # from routine bgc_fractions
    # produces Im,Is,(aka cinputm,cinputs), fractions f{r,k}2{p,a,c}x
    # also produces C:N input ratios which are not directly used.
    def get_bgcfr_params():
        fmicsom1=0.432
        fmicsom2=0.098
        fmicsom3=10.56
        fmicsom4=29.78
        fmicsom5=2.61
        res = {
        # 'Im':Im, # litter input
        # 'Is':Is, # litter input
        'fr2px':fmicsom1 * 0.30 * np.exp(1.3*clay),
        'fk2px':fmicsom2 * 0.20 * np.exp(0.8*clay),
        }
        #
        res['fr2cx'] = min(1.0-res['fr2px'], fmicsom3 * 0.10 * np.exp(-fmicsom5 * fmetave))
        res['fk2cx'] = min(1.0-res['fk2px'], fmicsom4 * 0.30 * np.exp(-fmicsom5 * fmetave))
        #
        res['fr2ax'] = 1.0-res['fr2px']-res['fr2cx']
        res['fk2ax'] = 1.0-res['fk2px']-res['fk2cx']
        return res
    #
    # form subroutine turnovert
    # produces :
    #tvmic{R,K} from fncpp,xtv=100,fmetave
    # betamic{R,K} from xbeta
    def get_turnover_params(
                            xbeta=1,
                            ):
        xtv = 100.0
        tvref = np.sqrt(fcnpp/xtv)
        tvref = max(0.6,min(1.3,tvref)) # 0.8-1.2 based on Wieder et al., 2015
        # CAVEAT : with fcnpp=500 xtv = 100, tvref = 1.3
        betamic = 1
        res = {
        'tvmicRx':0.00052 * tvref * np.exp(0.3 * fmetave) ,
        'tvmicKx':0.00024 * tvref * np.exp(0.1 * fmetave),
        'betamicR':betamic*xbeta,
        'betamicK':betamic*xbeta,
        }
        return res
    # subroutine desorpt
    # produces desorp as a function of "xdesorp" and "clay"
    def get_desorp_params(
                         ):
        # xdesorp=0.21,# optimized value by Haicheng.
        res = {
        # 'desorpx':xdesorp * (1.5e-5) * np.exp(-1.5*clay)
        'desorpx':xdesorp * np.exp(-1.5*clay)
        }
        return res
    # from subroutine Kmt
    # produces : K1,K2,K3,J1,J2,J3
    # they are used to produce K1x,....
    def get_K_params():
        sk =0.017
        skx=0.027  # mimics.py : xak= 12.7159
        xak = 1.0
        ak = 2.9 # Haicheng optimized value ,  initial was 10.0
        bk = 3.19
        xk1 =8.0
        xk2 =2.0
        xk3 =4.0
        xj1 =2.0
        xj2 =4.0
        xj3 =6.0
        xkclay = 1.0/np.exp(-2.0*np.sqrt(clay))
        km = xak * ak * np.exp(sk * tavg + bk)
        kmx = xak * ak * np.exp(skx * tavg + bk)
        res = {
        'K1x':km/xk1,
        'K2x':kmx/xk2,
        'K3x':km*xkclay/xk3,
        'J1x':km/xj1,
        'J2x':kmx/xj2,
        'J3x':km*xkclay/xj3,
        }
        return res
    #

    # from subroutine Vmaxt
    # produces V1,V2,V3,W1,W2,W3
    def get_V_params():
        sv = 0.063
        # xav = 14.9472
        xav = 4.24#4.24 #Haicheng optimized value for av,
        av = 8e-6 #Haicheng optimized value for av,
        # CAVEAT : in micmi.py xav = 14.9472 av= 8.0e-6 xav*av = 1.2e-4
        # THIS IS SO DIFFERENT that there seem to be a problem of scale
        # PERHAPS delt in the fortran code ??????
        bv = 5.47
        xv1= 10.0
        xv2= 2.0
        xv3= 10.0
        xw1= 3.0
        xw2= 3.0
        xw3= 2.0
        vmax = xav * av * np.exp(sv*tavg+ bv) * delt
        res = {
        'V1x':xv1*vmax,
        'V2x':xv2*vmax,
        'V3x':xv3*vmax,
        'W1x':xw1*vmax,
        'W2x':xw2*vmax,
        'W3x':xw3*vmax,
        }
        return res

    src_funcs = {
        'vmic_param_constant':get_vmic_const_params,
        'mget':get_mge_params,
        'cinput':get_cinput_params,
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
    if (verbose):
        print('constant params ({})'.format(len(cparams)))
        print(list(cparams.keys()))
        print('variable params ({})'.format(len(vparams_l)))
        print(vparams_l)

    def get_vparam_func(t):
        res = {}
        for kf in vfuncs_l:
            r = src_funcs[kf](t)
            for k,d in r.items():
                res[k] = d
        return res
    return cparams, get_vparam_func




def get_mimics_params_const_test_base(
        anpp=253, #[58-730]
        fmet=0.43,# [0.013,0.85]
        clay = 0.16, #  [0.03,0.39]modulates fr2cx,fk2cx,fr2ax,fk2ax,fr2px,fk2px, and desorp
        fcnpp  = 500, # fixes tvmicRx and tvmicKx (through tvref)
        layer_height=30.0,
        tavg = 15,
        delt = 1.0, #
        xdesorp=0.21,# optimized value by Haicheng.
        verbose=False
        ):
    """

    Parameters :
    Is,Im : litter inputs
    clay : modulates fr2cx,fk2cx,fr2ax,fk2ax,fr2px,fk2px, and desorp
            (exponential dependency)
    fcnpp : modulates tvmicRx and tvmicKx (through tvref)
    fmetave : modulates fr2cx,fk2cx,fr2ax,fk2ax,fr2px,fk2px,tvmicRx and tvmicKx
            ( exponential dependency)
    tavg : average temperature, modulates MM kinetics (exponential dep)
    Return :
    - a dictionnary for constant in time parameters
    - a unified utility function returning time-varying parameters as a function of t

    Both are built from a collection of various functions. Time dependency
    is detected using function signatures (any function having t in its signature
    is assumed time-dependent)
    """
    import inspect

    # common metaparameters
    fmetave= fmet


    # constant parameters
    # from routine vmic_param_constant
    # produces
    #Q1=4,Q2=4  (used for Q1x, Q2x)
    # fs=0.05,fm=0.05
    # sdepth, fracroot,diffsocx

    def get_vmic_const_params():
        res = {
            'fsx': 0.05,
            'fmx': 0.05,
            "Q1x":4.0,
            "Q2x":4.0,
        }
        return res

    # from routine mget  (possibly time dependant, but actually constant)
    def get_mge_params():
        res = {
        'MGER1':0.55,
        'MGER2':0.25,
        'MGER3':0.55,
        'MGEK1':0.75,
        'MGEK2':0.35,
        'MGEK3':0.75,
        }
        return res
    # added by DC : moved cinputs from bgcfr to specific routine
    def get_cinput_params():
        est_lit_in = anpp/(365*24)
        est_lit = est_lit_in * 1e-1
        I = est_lit / layer_height
        Im, Is = I * fmet,I*(1.0-fmet)
        res = {
            'Im':Im, # litter input
            'Is':Is, # litter input
        }
        return res
    # from routine bgc_fractions
    # produces Im,Is,(aka cinputm,cinputs), fractions f{r,k}2{p,a,c}x
    # also produces C:N input ratios which are not directly used.
    def get_bgcfr_params():
        fmicsom1=0.432
        fmicsom2=0.098
        fmicsom3=10.56
        fmicsom4=29.78
        fmicsom5=2.61
        res = {
        # 'Im':Im, # litter input
        # 'Is':Is, # litter input
        'fr2px':fmicsom1 * 0.30 * np.exp(1.3*clay),
        'fk2px':fmicsom2 * 0.20 * np.exp(0.8*clay),
        }
        #
        res['fr2cx'] = min(1.0-res['fr2px'], fmicsom3 * 0.10 * np.exp(-fmicsom5 * fmetave))
        res['fk2cx'] = min(1.0-res['fk2px'], fmicsom4 * 0.30 * np.exp(-fmicsom5 * fmetave))
        #
        res['fr2ax'] = 1.0-res['fr2px']-res['fr2cx']
        res['fk2ax'] = 1.0-res['fk2px']-res['fk2cx']
        return res
    #
    # form subroutine turnovert
    # produces :
    #tvmic{R,K} from fncpp,xtv=100,fmetave
    # betamic{R,K} from xbeta
    def get_turnover_params(
                            xbeta=1,
                            ):
        xtv = 100.0
        tvref = np.sqrt(fcnpp/xtv)
        tvref = max(0.6,min(1.3,tvref)) # 0.8-1.2 based on Wieder et al., 2015
        # CAVEAT : with fcnpp=500 xtv = 100, tvref = 1.3
        betamic = 1
        res = {
        'tvmicRx':0.00052 * tvref * np.exp(0.3 * fmetave) ,
        'tvmicKx':0.00024 * tvref * np.exp(0.1 * fmetave),
        'betamicR':betamic*xbeta,
        'betamicK':betamic*xbeta,
        }
        return res
    # subroutine desorpt
    # produces desorp as a function of "xdesorp" and "clay"
    def get_desorp_params(
                         ):
        # xdesorp=0.21,# optimized value by Haicheng.
        res = {
        # 'desorpx':xdesorp * (1.5e-5) * np.exp(-1.5*clay)
        'desorpx':xdesorp * np.exp(-1.5*clay)
        }
        return res
    # from subroutine Kmt
    # produces : K1,K2,K3,J1,J2,J3
    # they are used to produce K1x,....
    def get_K_params():
        sk =0.017
        skx=0.027  # mimics.py : xak= 12.7159
        xak = 1.0
        ak = 2.9 # Haicheng optimized value ,  initial was 10.0
        bk = 3.19
        xk1 =8.0
        xk2 =2.0
        xk3 =4.0
        xj1 =2.0
        xj2 =4.0
        xj3 =6.0
        xkclay = 1.0/np.exp(-2.0*np.sqrt(clay))
        km = xak * ak * np.exp(sk * tavg + bk)
        kmx = xak * ak * np.exp(skx * tavg + bk)
        res = {
        'K1x':km/xk1,
        'K2x':kmx/xk2,
        'K3x':km*xkclay/xk3,
        'J1x':km/xj1,
        'J2x':kmx/xj2,
        'J3x':km*xkclay/xj3,
        }
        return res
    #

    # from subroutine Vmaxt
    # produces V1,V2,V3,W1,W2,W3
    def get_V_params():
        sv = 0.063
        # xav = 14.9472
        xav = 4.24#4.24 #Haicheng optimized value for av,
        av = 8e-6 #Haicheng optimized value for av,
        # CAVEAT : in micmi.py xav = 14.9472 av= 8.0e-6 xav*av = 1.2e-4
        # THIS IS SO DIFFERENT that there seem to be a problem of scale
        # PERHAPS delt in the fortran code ??????
        bv = 5.47
        xv1= 10.0
        xv2= 2.0
        xv3= 10.0
        xw1= 3.0
        xw2= 3.0
        xw3= 2.0
        vmax = xav * av * np.exp(sv*tavg+ bv) * delt
        res = {
        'V1x':xv1*vmax,
        'V2x':xv2*vmax,
        'V3x':xv3*vmax,
        'W1x':xw1*vmax,
        'W2x':xw2*vmax,
        'W3x':xw3*vmax,
        }
        return res

    src_funcs = {
        'vmic_param_constant':get_vmic_const_params,
        'mget':get_mge_params,
        'cinput':get_cinput_params,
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
    if (verbose):
        print('constant params ({})'.format(len(cparams)))
        print(list(cparams.keys()))
        print('variable params ({})'.format(len(vparams_l)))
        print(vparams_l)

    def get_vparam_func(t):
        res = {}
        for kf in vfuncs_l:
            r = src_funcs[kf](t)
            for k,d in r.items():
                res[k] = d
        return res
    return cparams, get_vparam_func