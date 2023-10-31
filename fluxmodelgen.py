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
    def __init__(self,
                 pool_names,
                 source_names,
                 sink_names,
                 fluxes_desc,
                 graph_pos=None
                ):
        self.pool_names = pool_names
        self.pool2var_d = {k:'X{}'.format(i+1) for i,k in enumerate(pool_names)}
        self.vars2pool_d = {d:k for k,d in self.pool2var_d.items()}
        self.source_names = source_names
        self.sink_names = sink_names
        self.fluxes_desc = fluxes_desc
        self.graph_pos = graph_pos
        self._set_fluxes_expr()
        self._set_symbols()
        self._set_pool_fluxes()
        self._set_pool_fluxes_jac()
        self._set_source_fluxes()
        self._set_sink_fluxes()
        self._set_flux_graph()
    def _set_fluxes_expr(self):
        self.fluxes_expr = {}
        for src,dst,estr in self.fluxes_desc:
            print(src,dst)
            ee = sp.sympify(estr).subs(self.pool2var_d,simultaneous=True)
            if (src,dst) in self.fluxes_expr.keys():
                self.fluxes_expr[(src,dst)] += ee
            else:
                self.fluxes_expr[(src,dst)] = ee
    def _set_symbols(self):
        # collect symbols
        self.flux_symbs = {}
        for e in self.fluxes_expr.values():
            self.flux_symbs = set(list(self.flux_symbs)+list(e.free_symbols))
        self.var_symbs = [sp.Symbol(s) for s in self.pool2var_d.values()]
        self.param_symbs = [s for s in self.flux_symbs if s not in self.var_symbs]
        self.nvars = len(self.var_symbs)
        self.nparams = len(self.param_symbs)

    def _collect_fluxes(self,node_list):
        res = {k:sp.sympify("0") for k in node_list}
        for (src,dst),e in self.fluxes_expr.items():
            if (src in node_list):
                res[src] = res[src]-e
            if (dst in node_list):
                res[dst] = res[dst]+e
        post_func = sp.simplify
        # post_func = lambda x:x
        # post_func = sp.expand
        for k in res.keys():
            res[k] = post_func(res[k])
        return res
    def _set_pool_fluxes(self):
        self.pool_fluxes = self._collect_fluxes(self.pool_names)
    def _set_source_fluxes(self):
        self.source_fluxes = self._collect_fluxes(self.source_names)
    def _set_sink_fluxes(self):
        self.sink_fluxes = self._collect_fluxes(self.sink_names)

    def _set_pool_fluxes_jac(self):
        self.pool_fluxes_jac = {}
        for k,e in self.pool_fluxes.items():
            self.pool_fluxes_jac[k] = {}
            for s in self.var_symbs:
                ks = s.__repr__()
                self.pool_fluxes_jac[k][ks] = sp.diff(e,s)
    def _set_flux_graph(self):
        nodes_names = self.pool_names + self.source_names
        G =nx.DiGraph()
        G.add_nodes_from(nodes_names)
        G.add_edges_from((t for t in self.fluxes_expr.keys()))
        nx.set_edge_attributes(G,values=self.fluxes_expr,name='expr')
        self.flux_graph= G
    def display_props(self):
        pnames = ['{}({})'.format(k,d) for k,d in self.pool2var_d.items()]
        print('pools : {}'.format(' '.join(pnames)))
        print('sources : {}'.format(self.source_names))
        print('Variables ({})'.format(self.nvars))
        print(self.pool2var_d.values())
        print('Parameters({})'.format(self.nparams))
        print(self.param_symbs)
    def draw_flux_graph(self,ax,with_eqs=False):
        G = self.flux_graph
        if (self.graph_pos is None):
            pos= nx.layout.planar_layout(G)
        else:
            pos = self.graph_pos
        nx.draw_networkx_nodes(G,pos,node_size=2000,node_shape='o',alpha=0.5,ax=ax)
        nlabs = {k:k for k in G.nodes}
        for k,v in self.pool2var_d.items():
            nlabs[k] = '{}({})'.format(k,v)
        nx.draw_networkx_labels(G,pos,labels=nlabs,font_size=10,ax=ax)
        nx.draw_networkx_edges(G,pos,arrowsize=20,node_size=2000,ax=ax)
        if (with_eqs):
            elabs = {k:'${}$'.format(sp.latex(d)) for k,d in self.fluxes_expr.items()}
            nx.draw_networkx_edge_labels(G,pos,edge_labels=elabs,font_size=9,label_pos=0.5,ax=ax)
        return ax
    def get_param_empty_dic(self):
        return {s.__repr__():None for s in self.param_symbs}
    def get_residual_params(self,const_params):
        var_params = tuple([s for s in self.param_symbs if s.__repr__() not in const_params.keys()])
        var_params_s = [s.__repr__() for s in var_params]
        return var_params,var_params_s

    def get_model_funcs(self,const_params,vpar_func=None):
        subdc = {k:d for k,d in const_params.items()}
        X = [s for s in self.var_symbs]
        t = sp.Symbol('t')
        var_params,var_params_s = self.get_residual_params(const_params)
        my_expr = [e.evalf(subs=subdc) for e in self.pool_fluxes.values()]
        fraw = sp.lambdify((X,t)+var_params,expr=my_expr)
        jac = []
        for (k,d) in self.pool_fluxes_jac.items():
            jac.append([e.evalf(subs=subdc) for e in d.values()])
        jexpr = sp.Matrix(jac)

        dfraw = sp.lambdify((X,t)+var_params,jexpr)
        if (vpar_func is None):
            f = fraw
            df = dfraw
        else:
            def f(X,t):
                return fraw(X,t,**vpar_func(t))
            def df(X,t):
                return dfraw(X,t,**vpar_func(t))
        return f,df