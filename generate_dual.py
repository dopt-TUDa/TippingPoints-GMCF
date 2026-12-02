"""
This file is part of the program RODES:
Robust Optimization for the Design of Energy Systems

Content: functions to create dual model in pyscipopt

Year: 2025-2026

Authors: Jonas Alker,
         Henri Lefebvre
"""

import time
from pyscipopt import Model, quicksum
from probdata import Probdata, Variables, Constraints
from graph import LARGE_SUPPLY

def createAlphaVariables(model: Model, probdata: Probdata, vars: Variables, conss: Constraints) -> None:
   ''' creates alpha variables and adds them to model '''

   # bounds of alpha variables:
   # b_v <= 0 -> alpha \in [-inf, inf]
   # b_v > 0, b_v < LARGE_SUPPLY -> alpha \in [0, inf]
   # b_v >= LARGE SUPPLY -> alpha \in [0, 0]
   alphas = {node: model.addVar(name=f"alpha_{node}",
                                lb=0.0 if model.isGT(supply, 0.0) else -model.infinity(),
                                ub=model.infinity() if model.isLT(supply, LARGE_SUPPLY) else 0.0)
                                for node, supply in zip(probdata.nodes, probdata.supplies)}
   vars.alphavars = alphas

   print(f" - created {len(alphas)} alpha variables")
   return


def createBetaVariables(model: Model, probdata: Probdata, vars: Variables, conss: Constraints) -> None:
   ''' creates beta variables and adds them to model '''

   betas = [model.addVar(name=f"beta_{k}", lb=0.0, ub=model.infinity())
            if not probdata.unconstrained[index] else None
            for k, index in enumerate(probdata.edgeindex)]
   vars.betavars = betas

   print(f" - created {sum([var is not None for var in betas])} beta variables")
   return


def createDualVariables(model: Model, probdata: Probdata, vars: Variables, conss: Constraints) -> None:
   ''' creates all dual variables and adds them to model '''

   createAlphaVariables(model, probdata, vars, conss)
   createBetaVariables(model, probdata, vars, conss)

   return


def computeBetaVariablesUb(model: Model, probdata: Probdata, betavars, vars: Variables, conss: Constraints) -> None:
   ''' computes and sets upper bounds for beta variables '''

   for beta, index in zip(betavars, probdata.edgeindex):
      ub = probdata.nwdcosts[index]
      model.tightenVarUb(beta, ub)

   return


def createDualConstraintsToFlowVariables(model: Model, probdata: Probdata, vars: Variables, conss: Constraints, costs: list) -> None:
   ''' creates dual constraint to flow variables and adds them to model

   optionally cost parameters can be substituted by cost variables
   '''

   alphavars = vars.alphavars
   betavars = vars.betavars

   # Constraint: alpha_u - mu_a * alpha_v + beta_a <= c_a for all arcs a = (u,v)
   ctrs = [model.addCons(mu * alphavars[v] - alphavars[u] - betavars[k] <= cost, name=f"arcdual_{k}")
           if betavars[k] is not None else
           model.addCons(mu * alphavars[v] - alphavars[u] <= cost, name=f"arcdual_{k}")
           for k, (u, v, mu, cost) in enumerate(zip(probdata.sources, probdata.targets, probdata.effs, costs))]
   conss.dualflowconss = ctrs

   print(f" - created {len(ctrs)} dual flow constraints")
   return


def createDualConstraintsToDesignVariables(model: Model, probdata: Probdata, vars: Variables, conss: Constraints, designcost: list) -> None:
   ''' creates dual constraint to design variables and adds them to model '''

   betavars = vars.betavars

   # Constraint: sum_{a: e(a) = e} -beta_a <= d_e for each design edge e
   from collections import defaultdict
   edge_to_arcs = defaultdict(list)
   for arc_index, edge_index in enumerate(probdata.edgeindex):
      edge_to_arcs[edge_index].append(arc_index)

   ctrs = [model.addCons(quicksum(betavars[k] for k in arc_indices) <= designcost[e], name=f"designbudget_{e}")
           if not probdata.unconstrained[e] else None
           for e, arc_indices in edge_to_arcs.items()]
   conss.dualdesignconss = ctrs

   print(f" - created {sum([cons is not None for cons in ctrs])} dual design constraints")
   return


def createDualConstraints(model: Model, probdata: Probdata, vars: Variables, conss: Constraints, costs: list, designcost: list) -> None:
   ''' creates all dual constraints and adds them to model '''

   createDualConstraintsToFlowVariables(model, probdata, vars, conss, costs)
   createDualConstraintsToDesignVariables(model, probdata, vars, conss, designcost)

   return


def createDualObjectiveExpression(model: Model, probdata: Probdata, vars: Variables):
   ''' creates dual objective expression and objetive sense '''

   alphavars = vars.alphavars

   expression = - quicksum(supply * alpha
                           for supply, alpha in zip(probdata.supplies, vars.alphavars.values())
                           if not ( model.isFeasZero(alpha.getLbGlobal()) and model.isFeasZero(alpha.getUbGlobal()) ) )
   sense = "maximize"
   return expression, sense


def createNominalDualProblem(model: Model, probdata: Probdata) -> tuple[Variables, Constraints]:
   ''' creates variables and constraints for nominal dual problem '''

   print("creating nominal dual problem...")
   start = time.time()

   vars = Variables()
   conss = Constraints()

   # use nominal costs
   costs = probdata.costs
   designcost = probdata.nwdcosts

   createDualVariables(model, probdata, vars, conss)
   createDualConstraints(model, probdata, vars, conss, costs, designcost)

   objective, sense = createDualObjectiveExpression(model, probdata, vars)

   model.setObjective(objective, sense)

   print(f"... done - ({time.time() - start:.2f}s)\n")

   return vars, conss
