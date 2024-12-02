#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 31 17:16:35 2023
Copyright CNRS
@author: david.coulette@ens-lyon.fr
"""

import sympy as sp
import numpy as np
import scipy as sc
import networkx as nx

class EDOFluxModel:
    def __init__(self,fluxes_desc,simplify_exprs=True):
        self.simplify_exprs = simplify_exprs
        self.fluxes_desc = fluxes_desc
        self._set_pool_names()
        self._set_fluxes_expr()
        self._set_symbols()
        self._set_pool_fluxes()
        self._set_pool_fluxes_jac()
        self._set_flux_graph()
    def _set_pool_names(self):
        _tmp_l = []
        for src,dst,f in self.fluxes_desc:
            _tmp_l.append(src)
            _tmp_l.append(dst)
        self.pool_names = list(set(_tmp_l))
        self.n_pools = len(self.pool_names)
    def _set_fluxes_expr(self):
        self.fluxes_expr = {}
        for src,dst,estr in self.fluxes_desc:
            ee = sp.sympify(estr)
            if (src,dst) in self.fluxes_expr.keys():
                self.fluxes_expr[(src,dst)] += ee
            else:
                self.fluxes_expr[(src,dst)] = ee
    def _set_symbols(self):
        self.pool_symbols = [sp.Symbol(s) for s in self.pool_names]
        self.flux_symbols = {}
        for e in self.fluxes_expr.values():
            if (self.simplify_exprs):
                ee = sp.simplify(e)
            else:
                ee = e
            self.flux_symbols = set(list(self.flux_symbols)+list(ee.free_symbols))
        self.flux_symbols = list(self.flux_symbols)
        self.active_pools_symbols = [s for s in self.pool_symbols if s in self.flux_symbols]
        self.active_pools_names = [s.__repr__() for s in self.active_pools_symbols]
        self.n_pools_active = len(self.active_pools_names)
        self.passive_pools_symbols = [s for s in self.pool_symbols if s not in self.active_pools_symbols]
        self.passive_pools_names = [s.__repr__() for s in self.passive_pools_symbols]
        self.n_pools_passive = len(self.passive_pools_names)
        self.param_symbols = [s for s in self.flux_symbols if s not in self.pool_symbols]
        self.param_names = [s.__repr__() for s in self.param_symbols]
        self.n_params = len(self.param_names)

    def _collect_fluxes(self,pool_list):
        res = {k:sp.sympify("0") for k in pool_list}
        for (src,dst),e in self.fluxes_expr.items():
            if (src in pool_list):
                res[src] = res[src]-e
            if (dst in pool_list):
                res[dst] = res[dst]+e
        if (self.simplify_exprs):
            for k in res.keys():
                res[k] = sp.simplify(res[k])
        return res
    def _set_pool_fluxes(self):
        self.pool_fluxes = self._collect_fluxes(self.pool_names)
        self.active_pool_fluxes = {k:self.pool_fluxes[k] for k in self.active_pools_names}
        self.passive_pools_fluxes = {k:self.pool_fluxes[k] for k in self.passive_pools_names}
    def _set_pool_fluxes_jac(self):
        self.pool_fluxes_jac = {}
        for k,e in self.pool_fluxes.items():
            self.pool_fluxes_jac[k] = {}
            for s in self.pool_symbols:
                ks = s.__repr__()
                self.pool_fluxes_jac[k][ks] = sp.diff(e,s)

    def _set_flux_graph(self):
        nodes_names = self.pool_names
        G =nx.DiGraph()
        G.add_nodes_from(nodes_names)
        G.add_edges_from((t for t in self.fluxes_expr.keys()))
        nx.set_edge_attributes(G,values=self.fluxes_expr,name='expr')
        self.flux_graph= G

    # def get_pool_dummyvar_maps(self,pool_order=None,istart=1,dummy_v='X'):
    #     res = {}
    #     i = 1
    #     if (pool_order is not None):
    #         for p in pool_order:
    #             assert(p in self.pool_names)
    #             res[p] = '{}{}'.format(dummy_v,i)
    #             i+=1
    #     for p in self.active_pools_names+self.passive_pools_names:
    #         if (p not in res.keys()):
    #             res[p] = '{}{}'.format(dummy_v,i)
    #             i+=1
    #     nv = i
    #     res_inv = {d:k for k,d in res.items()}
    #     var_symbs = [sp.Symbol(k) for k in res.values()]
    #     # var_symbs = sp.symbols('{}:{}'.format())
    #     return res,res_inv,var_symbs

    def get_pool_dummyvar_maps(self,pool_order=None,istart=0,dummy_v='X'):
        pnames = []
        if (pool_order is not None):
            for p in pool_order:
                assert(p in self.pool_names)
                pnames.append(p)
        for p in self.active_pools_names+self.passive_pools_names:
            if (p not in pnames):
                pnames.append(p)
        nv =len(pnames)
        var_symb = sp.IndexedBase(dummy_v,shape=(nv,),offset=istart)
        res = {k:var_symb[i+istart] for i,k in enumerate(pnames)}
        res_inv = {d.__repr__():k for k,d in res.items()}
        return res,res_inv,var_symb

    def get_param_empty_dic(self):
        return {s.__repr__():None for s in self.param_symbols}

    def get_residual_params(self,const_params):
        var_params = tuple([s for s in self.param_symbols if s.__repr__() not in const_params.keys()])
        var_params_s = [s.__repr__() for s in var_params]
        return var_params,var_params_s

    def display_props(self):
        print('Pools ({})'.format(self.n_pools))
        print(self.pool_names)
        print('Active pools ({})'.format(self.n_pools_active))
        print(self.active_pools_names)
        print('Passive pools ({})'.format(self.n_pools_passive))
        print(self.passive_pools_names)
        print('Parameters ({})'.format(self.n_params))
        print(self.param_names)

    def draw_flux_graph(self,ax,graph_pos,with_eqs=False,dummy_pools=False,pool_order=None,istart=1,dummy_v='X'):
        G = self.flux_graph
        if (graph_pos is None):
            pos= nx.layout.planar_layout(G)
        else:
            pos = graph_pos
        nx.draw_networkx_nodes(G,pos,node_size=2000,node_shape='o',alpha=0.5,ax=ax)
        nlabs = {k:k for k in G.nodes}
        if (dummy_pools):
            p2var,v2pool = self.get_pool_dummyvar_maps(pool_order,istart,dummy_v)
            for k,v in p2var.items():
                nlabs[k] = '{}({})'.format(k,v)
        nx.draw_networkx_labels(G,pos,labels=nlabs,font_size=10,ax=ax)
        nx.draw_networkx_edges(G,pos,arrowsize=20,node_size=2000,ax=ax)
        if (with_eqs):
            if (dummy_pools):
                elabs = {k:'${}$'.format(sp.latex(d.subs(p2var))) for k,d in self.fluxes_expr.items()}
            else:
                elabs = {k:'${}$'.format(sp.latex(d)) for k,d in self.fluxes_expr.items()}
            nx.draw_networkx_edge_labels(G,pos,edge_labels=elabs,font_size=9,label_pos=0.5,ax=ax)
        return ax
    def get_pool_fluxes(self,only_active=False,pool_order=None,istart=1,dummy_v='X'):
        p2v,v2p,X = self.get_pool_dummyvar_maps(pool_order,istart,dummy_v)
        if (only_active):
            vlist = [k for k in p2v.keys() if k in self.active_pools_names]
        else:
            vlist = [k for k in p2v.keys()]
        fexprs = {k:self.pool_fluxes[k].subs(p2v) for k in vlist}
        dfexprs = {}
        for k in vlist:
            dfexprs[k] = {}
            for kk in vlist:
                dfexprs[k][kk] = self.pool_fluxes_jac[k][kk].subs(p2v)
        p2vred = {k:p2v[k] for k in vlist}
        return fexprs,dfexprs,X,vlist,p2vred

    def get_subst_pool_fluxes(self,pool_names=[],subst_params={}):
        if (pool_names == []):
            pool_names = list(self.pool_fluxes.keys())
        res = {k: self.pool_fluxes[k].subs(subst_params) for k in pool_names}
        return res

    def get_model_funcs(self,const_params,
                        vpar_func=None,
                        only_active=False,
                        pool_order=None,istart=0,dummy_v='X',
                        force_t_dep=True,
                        full_output=True,
                       ):
        fexprs,dfexprs,X,vlist,p2vred = self.get_pool_fluxes(only_active,pool_order,istart,dummy_v)
        subdc = {k:d for k,d in const_params.items()}
        var_params,var_params_s = self.get_residual_params(const_params)
        my_expr = [e.evalf(subs=subdc) for e in fexprs.values()]

        deps_t = len(var_params) > 0
        if (deps_t or force_t_dep):
            t = sp.Symbol('t')
            raw_arg = (X,t)
        else:
            raw_arg = (X,)
        fraw = sp.lambdify(raw_arg+var_params,expr=my_expr)
        jac = []
        for (k,d) in dfexprs.items():
            jac.append([e.evalf(subs=subdc) for e in d.values()])
        jexpr = sp.Matrix(jac)

        dfraw = sp.lambdify(raw_arg+var_params,jexpr)
        if (vpar_func is None):
            f = fraw
            df = dfraw
        else:
            def f(X,t):
                return fraw(X,t,**vpar_func(t))
            def df(X,t):
                return dfraw(X,t,**vpar_func(t))
        if (full_output):
            return f, df, X, vlist, p2vred, fraw, dfraw
        else:
            return f,df

    def get_flux_functions_keys(self):
        """
        Return the list of individual fluxes names as tuple of strings (src,dest)
        """
        return list(self.fluxes_expr.keys())
    def get_flux_function(self,kflux,const_params,
                             vpar_func=None,
                             pool_order=None,
                             istart=0,
                             dummy_v='X',
                             force_t_dep=True):
        """
        Parameters:
        
        kflux : 2-tuple of strings (src,dest) 
            Identifier of the flux sources and destination pools
        vpar_func (optional): function 
            Function returning a dictionnary of time variable parameters
        pool_order : list of strings
            List of pools names defining the mapping between pools and array indexes
            for the vectorial input (dummy variable) of the generated function
        istart : int
            Starting index for the dummy variable names
        force_t_dep : bool
            Force the returned function signature to include t as an argument
            even if there are no explicit time dependencies in the model. 

        Returns : a numerical function taking a dummy vector of pool values X and time and returning
                  the value of the flux from pool klux[0] to pool kflux[1]
        """
        p2v,v2p,X = self.get_pool_dummyvar_maps(pool_order,istart,dummy_v)
        var_params,var_params_s = self.get_residual_params(const_params)
        subdc = {k:d for k,d in const_params.items()}
        fexpr = self.fluxes_expr[kflux].subs(p2v).evalf(subs=subdc)
        
        
        deps_t = len(var_params) > 0
        if (deps_t or force_t_dep):
            t = sp.Symbol('t')
            raw_arg = (X,t)
        else:
            raw_arg = (X,) 
        fraw = sp.lambdify(raw_arg+var_params,expr=fexpr)
        if (vpar_func is None):
            f = fraw
        else:
            def f(X,t):
                return fraw(X,t,**vpar_func(t))
        return f

    def get_function_from_expr(self,exp_str,const_params,
                             vpar_func=None,
                             pool_order=None,
                             istart=0,
                             dummy_v='X',
                             force_t_dep=True):
        p2v,v2p,X = self.get_pool_dummyvar_maps(pool_order,istart,dummy_v)
        var_params,var_params_s = self.get_residual_params(const_params)
        subdc = {k:d for k,d in const_params.items()}
        fexpr = sp.sympify(exp_str).subs(p2v).evalf(subs=subdc)
        deps_t = len(var_params) > 0
        if (deps_t or force_t_dep):
            t = sp.Symbol('t')
            raw_arg = (X,t)
        else:
            raw_arg = (X,) 
        fraw = sp.lambdify(raw_arg+var_params,expr=fexpr)
        if (vpar_func is None):
            f = fraw
        else:
            def f(X,t):
                return fraw(X,t,**vpar_func(t))
        return f     

    def get_model_exprs_for_codegen(self,const_params,
                                vpar_func=None,
                                only_active=False,
                                pool_order=None,istart=1,dummy_v='X'
                                ):
        fexprs,dfexprs,X,vlist,p2vred = self.get_pool_fluxes(only_active,pool_order,istart,dummy_v)
        subdc = {k:d for k,d in const_params.items()}
        var_params,var_params_s = self.get_residual_params(const_params)
        fexpr = [e.evalf(subs=subdc) for e in fexprs.values()]
        jac = []
        for (k,d) in dfexprs.items():
            jac.append([e.evalf(subs=subdc) for e in d.values()])
        jexpr = sp.Matrix(jac)

        return fexpr,jexpr,X

    def get_model_funcs_fortran(self,const_params,
                                vpar_func=None,
                                only_active=False,
                                pool_order=None,istart=1,dummy_v='X',
                                param_dtype_name = None,
                                ):
        from sympy.printing.fortran import FCodePrinter
        fexprs,dfexprs,X,vlist,p2vred = self.get_pool_fluxes(only_active,pool_order,istart,dummy_v)
        subdc = {k:d for k,d in const_params.items()}
        t = sp.Symbol('t')
        vp,vp_s = self.get_residual_params(const_params)
        fe = [e.evalf(subs=subdc) for e in fexprs.values()]
        jac = []
        for (k,d) in dfexprs.items():
            jac.append([e.evalf(subs=subdc) for e in d.values()])
        je = sp.Matrix(jac)

        class MIMICSPrinter(FCodePrinter):
            def _print_Symbol(self,expr):
                if ((expr in vp) and param_dtype_name is not None):
                    return self._print('{}%{}'.format(param_dtype_name,expr.__repr__()))
                else:
                    return self._print(expr.__repr__())
        ssets = dict(source_format='free',contract=False,standard=2003)
        myprinter = MIMICSPrinter(ssets)
        y = sp.IndexedBase('y',shape=(len(fe,)),offset=1)
        yv = [y[i] for i in range(1,len(fe)+1)]
        fc = myprinter.doprint(fe,assign_to=yv)
        dfc = myprinter.doprint(je,assign_to='dy')
        return fc,dfc
