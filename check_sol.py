"""
This file is part of the program RODES:
Robust Optimization for the Design of Energy Systems

Content: functions to check solutions

Year: 2025-2026

Author: Jonas Alker
"""

from pyscipopt import Model
from probdata import Probdata, Variables
from graph import LARGE_SUPPLY

def checkSolKKTFlowCons(model: Model, probdata: Probdata, solmodel: Model, sol, vars: Variables) -> bool:
   ''' checks complementarity constraint for flow conservation constraint for a given solution '''

   flowvars = vars.flowvars
   alphavars = vars.alphavars

   for node, supply in zip(probdata.nodes, probdata.supplies):
      if model.isLE(supply, 0.0) or model.isGE(supply, LARGE_SUPPLY):
         continue

      outflow = sum(solmodel.getSolVal(sol, flowvars[k]) for k, source in enumerate(probdata.sources) if source == node)
      inflow = sum(probdata.effs[k] * solmodel.getSolVal(sol, flowvars[k]) for k, target in enumerate(probdata.targets) if target == node)
      alpha = solmodel.getSolVal(sol, alphavars[node])

      if not model.isFeasZero(supply - (outflow - inflow)) and not model.isFeasZero(alpha):
         print(f"complementarity for flow conservation constraint at {node} not satisfied: supply - (outflow - inflow): {supply - (outflow - inflow)}, alpha: {alpha}")
         return False

   return True


def checkSolKKTCapacity(model: Model, probdata: Probdata, solmodel: Model, sol, vars: Variables) -> bool:
   ''' checks complementarity constraint for capacity constraint for a given solution '''

   flowvars = vars.flowvars
   designvars = vars.designvars
   betavars = vars.betavars

   for k, index in enumerate(probdata.edgeindex):
      if probdata.unconstrained[index]:
         continue
      des = solmodel.getSolVal(sol, designvars[index])
      flw = solmodel.getSolVal(sol, flowvars[k])
      beta = solmodel.getSolVal(sol, betavars[k])

      if not model.isFeasZero(des - flw) and not model.isFeasZero(beta):
         print(f"complementarity for capacity constraint not satisfied: des - flw: {des - flw}, beta: {beta}")
         return False

   return True


def checkSolKKTFlowvars(model: Model, probdata: Probdata, solmodel: Model, sol, vars: Variables) -> bool:
   ''' checks complementarity constraint for flow variables for a given solution '''

   flowvars = vars.flowvars
   alphavars = vars.alphavars
   betavars = vars.betavars
   costvars = vars.costvars

   for k, (u, v, mu) in enumerate(zip(probdata.sources, probdata.targets, probdata.effs)):
      cost = solmodel.getSolVal(sol, costvars[k])
      flw = solmodel.getSolVal(sol, flowvars[k])
      alphau = solmodel.getSolVal(sol, alphavars[u])
      alphav = solmodel.getSolVal(sol, alphavars[v])
      beta = solmodel.getSolVal(sol, betavars[k]) if betavars[k] is not None else 0.0

      if not model.isFeasZero(flw) and not model.isFeasZero(cost - (mu * alphav - alphau - beta)):
         print(f"complementarity for flowvar not satisfied: flowvar: {flw}, cost - (mu * alphav - alphau - beta): {cost - (mu * alphav - alphau - beta)}")
         return False

   return True


def checkSolKKTDesignvars(model: Model, probdata: Probdata, solmodel: Model, sol, vars: Variables) -> bool:
   ''' checks complementarity constraint for design variables for a given solution '''

   designvars = vars.designvars
   betavars = vars.betavars
   designcostvars = vars.designcostvars

   # Constraint: sum_{a: e(a) = e} -beta_a <= d_e for each design edge e
   from collections import defaultdict
   edge_to_arcs = defaultdict(list)
   for arc_index, edge_index in enumerate(probdata.edgeindex):
      edge_to_arcs[edge_index].append(arc_index)

   for e, arc_indices in edge_to_arcs.items():
      if probdata.unconstrained[e]:
         continue
      betavarsum = sum(solmodel.getSolVal(sol, betavars[k]) for k in arc_indices)
      des = solmodel.getSolVal(sol, designvars[e])
      Cdes = solmodel.getSolVal(sol, designcostvars[e])

      if not model.isFeasZero(des) and not model.isFeasZero(Cdes - betavarsum):
         print(f"complementarity for designvar not satisfied: designvar: {des}, designcost - betavarsum: {des - betavarsum}")
         return False

   return True


def checkSolKKT(model: Model, probdata: Probdata, solmodel: Model, sol, vars: Variables) -> bool:
   ''' checks complementarity constraints for a given solution '''

   feasflow = checkSolKKTFlowCons(model, probdata, solmodel, sol, vars)
   feascap = checkSolKKTCapacity(model, probdata, solmodel, sol, vars)
   feasflvar = checkSolKKTFlowvars(model, probdata, solmodel, sol, vars)
   feasdesvar = checkSolKKTDesignvars(model, probdata, solmodel, sol, vars)

   if feasflow and feascap and feasflvar and feasdesvar:
      print("solution satisfies complementarity constraints")
      return True
   else:
      return False


def checkFlowconsConss(model: Model, probdata: Probdata, solmodel: Model, sol, vars: Variables) -> bool:
   ''' checks flow conservation constraints for a given solution '''

   flowvars = vars.flowvars

   for node, supply in zip(probdata.nodes, probdata.supplies):
      outflow = sum(solmodel.getSolVal(sol, flowvars[k]) for k, source in enumerate(probdata.sources) if source == node)
      inflow = sum(probdata.effs[k] * solmodel.getSolVal(sol, flowvars[k]) for k, target in enumerate(probdata.targets) if target == node)

      if model.isGT(supply, 0.0) and model.isFeasNegative(supply - (outflow - inflow)):
         print(f"flow conservation constraint for supply node not satisfied: outflow: {outflow}, inflow: {inflow}, supply: {supply}")
         return False
      elif model.isLE(supply, 0.0) and not model.isFeasZero(supply - (outflow - inflow)):
         print(f"flow conservation constraint not satisfied: outflow: {outflow}, inflow: {inflow}, supply: {supply}")
         return False

   return True


def checkCapacityConss(model: Model, probdata: Probdata, solmodel: Model, sol, vars: Variables) -> bool:
   ''' checks capacity constraints for a given solution '''

   flowvars = vars.flowvars
   designvars = vars.designvars

   for k, index in enumerate(probdata.edgeindex):
      if probdata.unconstrained[index]:
         continue
      des = solmodel.getSolVal(sol, designvars[index])
      flw = solmodel.getSolVal(sol, flowvars[k])

      if model.isFeasNegative(des - flw):
         print(f"capacity constraint not satisfied: designvar: {des}, flowvar: {flw}")
         return False

   return True


def checkSolPrimalConss(model: Model, probdata: Probdata, solmodel: Model, sol, vars: Variables) -> bool:
   ''' checks primal constraints for a given solution '''

   feasflw = checkFlowconsConss(model, probdata, solmodel, sol, vars)
   feascap = checkCapacityConss(model, probdata, solmodel, sol, vars)

   if feasflw and feascap:
      print("solution satisfies primal constraints")
      return True
   else:
      return False


def checkSolDualForFlowvars(model: Model, probdata: Probdata, solmodel: Model, sol, vars: Variables) -> bool:
   ''' checks dual constraint corresponding to flow variable for a given solution '''

   alphavars = vars.alphavars
   betavars = vars.betavars
   costvars = vars.costvars

   for k, (u, v, mu) in enumerate(zip(probdata.sources, probdata.targets, probdata.effs)):
      cost = solmodel.getSolVal(sol, costvars[k]) if costvars is not None else probdata.costs[k]
      alphau = solmodel.getSolVal(sol, alphavars[u])
      alphav = solmodel.getSolVal(sol, alphavars[v])
      beta = solmodel.getSolVal(sol, betavars[k]) if betavars[k] is not None else 0.0

      if model.isFeasNegative(cost - (mu * alphav - alphau - beta)):
         print(f"dual constraint for flowvar not satisfied: cost: {cost}, mu*alpha_v - alpha_u - beta: {mu * alphav - alphau - beta}")
         return False

   return True


def checkSolDualForDesignvars(model: Model, probdata: Probdata, solmodel: Model, sol, vars: Variables) -> bool:
   ''' checks dual constraint corresponding to design variable for a given solution '''

   betavars = vars.betavars
   designcostvars = vars.designcostvars

   # Constraint: sum_{a: e(a) = e} -beta_a <= d_e for each design edge e
   from collections import defaultdict
   edge_to_arcs = defaultdict(list)
   for arc_index, edge_index in enumerate(probdata.edgeindex):
      edge_to_arcs[edge_index].append(arc_index)

   for e, arc_indices in edge_to_arcs.items():
      if probdata.unconstrained[e]:
         continue
      betavarsum = sum(solmodel.getSolVal(sol, betavars[k]) for k in arc_indices)
      Cdes = solmodel.getSolVal(sol, designcostvars[e]) if designcostvars is not None else probdata.nwdcosts[e]

      if model.isFeasNegative(Cdes - betavarsum):
         print(f"dual constraint for designvar not satisfied: designcost: {Cdes}, betavarsum: {betavarsum}")
         return False

   return True


def checkSolDualConss(model: Model, probdata: Probdata, solmodel: Model, sol, vars: Variables) -> bool:
   ''' checks dual constraints for a given solution '''

   feasflowvar = checkSolDualForFlowvars(model, probdata, solmodel, sol, vars)
   feasdesvar = checkSolDualForDesignvars(model, probdata, solmodel, sol, vars)

   if feasflowvar and feasdesvar:
      print("solution satisfies dual constraints")
      return True
   else:
      return False


def checkSolStrongDuality(model: Model, probdata: Probdata, solmodel: Model, sol, vars: Variables ) -> bool:
   ''' checks strong duality constraint for a given solution '''

   flowvars = vars.flowvars
   designvars = vars.designvars
   alphavars = vars.alphavars
   costvars = vars.costvars
   designcostvars = vars.designcostvars

   flow_cost = sum(solmodel.getSolVal(sol, costvars[k]) * solmodel.getSolVal(sol, flowvars[k])
                   if costvars is not None else probdata.costs[k] * solmodel.getSolVal(sol, flowvars[k])
                   for k in range(probdata.m))
   design_cost = 0.0
   for k in range(len(designvars)):
      if designvars[k] is None:
         continue
      designcost = solmodel.getSolVal(sol, designcostvars[k]) if designcostvars is not None else probdata.nwdcosts[k]
      design_cost += designcost * solmodel.getSolVal(sol, designvars[k])

   dual_obj = - sum(probdata.supplies[i] * solmodel.getSolVal(sol, alphavars[node]) for i, node in enumerate(probdata.nodes))

   if model.isFeasNegative(dual_obj - (flow_cost + design_cost)):
      print(f"strong duality constraint not satisfied: primal obj: {flow_cost + design_cost}, dual obj: {dual_obj}")
      return False

   print("solution satisfies strong duality constraints")
   return True
