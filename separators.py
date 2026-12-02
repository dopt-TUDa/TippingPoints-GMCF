"""
This file is part of the program RODES:
Robust Optimization for the Design of Energy Systems

Content: Separators for TP
- Strongdual - creates linear relaxation of strong duality constraint

Year: 2025-2026

Author: Jonas Alker
"""

from pyscipopt import Model, SCIP_RESULT, Sepa
from probdata import Probdata, Variables
from generate_dual import createDualObjectiveExpression
from generate_bilevel import suppress_print
from generate_primal import computePrimalObjUb


class Strongdual(Sepa):
   ''' separator for strong duality constraint, based on primal objective bounds '''

   def __init__(self, probdata: Probdata, vars: Variables) -> None:
      ''' presolver initialization method, store probdata and variables '''

      super().__init__()
      self.probdata = probdata
      self.vars = vars
      self.bestobj = 1e20 # best obj separator has been called with

   def sepaexeclp(self) -> dict:
      result_dict = dict()
      result_dict["result"] = SCIP_RESULT.DIDNOTRUN
      model: Model = self.model
      probdata: Probdata = self.probdata
      vars: Variables = self.vars

      objval = model.getPrimalbound()

      if model.isGE(objval, self.bestobj):
         return result_dict

      self.bestobj = objval
      result_dict["result"] = SCIP_RESULT.DIDNOTFIND

      costlbs = [var.getLbGlobal() for var in vars.costvars]
      costubs = [var.getUbGlobal() for var in vars.costvars]
      designcostlbs = [var.getLbGlobal() if var is not None else 0.0 for var in vars.designcostvars]
      designcostubs = [var.getUbGlobal() if var is not None else 0.0 for var in vars.designcostvars]

      with suppress_print():
         primal_lb = computePrimalObjUb(probdata, costlbs, designcostlbs)
         primal_ub = computePrimalObjUb(probdata, costubs, designcostubs)

      dual_obj, _ = createDualObjectiveExpression(model, probdata, vars)

      model.addCons(primal_lb <= dual_obj)
      model.addCons(dual_obj <= primal_ub)

      result_dict["result"] = SCIP_RESULT.CONSADDED

      return result_dict
