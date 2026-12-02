"""
This file is part of the program RODES:
Robust Optimization for the Design of Energy Systems

Content: functions to create primal model in pyscipopt

Year: 2025-2026

Authors: Jonas Alker,
         Henri Lefebvre
"""

import time
from pyscipopt import Model, quicksum
from probdata import Probdata, Variables, Constraints
from graph import LARGE_SUPPLY


def createFlowVars(model: Model, probdata: Probdata, vars: Variables, conss: Constraints) -> None:
   ''' creates flow variables and adds them to model '''

   flowvars = [ model.addVar(name=source+"_"+target, vtype="C", lb=0.0, ub=model.infinity()) for source, target in zip(probdata.sources, probdata.targets) ]
   vars.flowvars = flowvars

   print(f" - created {len(flowvars)} flow variables")
   assert( len(flowvars) == probdata.m)
   return


def createDesignVars(model: Model, probdata: Probdata, vars: Variables, conss: Constraints) -> None:
   ''' creates design variables and adds them to model '''

   designvars = [ model.addVar(name=f"D_" + probdata.edgenames[k], vtype="C", lb=0.0, ub=model.infinity())
                  if not probdata.unconstrained[k] else None
                  for k, nwdcost in enumerate(probdata.nwdcosts) ]
   vars.designvars = designvars

   print(f" - created {sum([var is not None for var in designvars])} design variables")
   return


def createFlowconsConss(model, probdata: Probdata, vars: Variables, conss: Constraints) -> None:
   ''' creates flow conservation constraints and adds them to model '''

   flowvars = vars.flowvars

   flowconss = [ model.addCons(quicksum(flowvars[k] for k, source in enumerate(probdata.sources) if source == node)
                               - quicksum(probdata.effs[k] * flowvars[k] for k, target in enumerate(probdata.targets) if target == node) == supply,
                               name=f"flcons_{node}")
                               for node, supply in zip(probdata.nodes, probdata.supplies) if model.isLE(supply, 0.0) ]
   # for supply nodes wie create a \leq constraint, if supply is bounded, else we do not not create any constraint
   flowconss += [ model.addCons(quicksum(flowvars[k] for k, source in enumerate(probdata.sources) if source == node)
                               - quicksum(probdata.effs[k] * flowvars[k] for k, target in enumerate(probdata.targets) if target == node) <= supply,
                               name=f"flcons_{node}")
                               for node, supply in zip(probdata.nodes, probdata.supplies) if model.isGT(supply, 0.0) and model.isLT(supply, LARGE_SUPPLY) ]
   conss.flowconss = flowconss

   print(f" - created {len(flowconss)} flow conservation constraints")
   return


def createCapacityConss(model, probdata: Probdata, vars: Variables, conss: Constraints) -> None:
   ''' creates capacity constraints and adds them to model '''

   flowvars = vars.flowvars
   designvars = vars.designvars

   capacityconss = [ model.addCons(flowvars[k] <= designvars[index], name=f"capcons_{k}_{index}")
                               if designvars[index] is not None else None
                               for k, index in enumerate(probdata.edgeindex) ]
   conss.capacityconss = capacityconss

   print(f" - created {sum([cons is not None for cons in capacityconss])} capacity constraints")
   return


def createVarsNominal(model: Model, probdata: Probdata, vars: Variables, conss: Constraints) -> None:
   ''' creates all variables necessary for nominal problem and adds them to model '''

   createFlowVars(model, probdata, vars, conss)
   createDesignVars(model, probdata, vars, conss)

   return


def createConssNominal(model: Model, probdata: Probdata, vars: Variables, conss: Constraints) -> None:
   ''' creates all constraints necessary for nominal problem and adds them to model '''

   createFlowconsConss(model, probdata, vars, conss)
   createCapacityConss(model, probdata, vars, conss)

   return


def createPrimalObjectiveExpression(probdata, vars: Variables, costs: list, designcosts: list):
   ''' creates primal objective expression and objetive sense '''

   flowvars = vars.flowvars
   designvars = vars.designvars

   flow_cost = quicksum(costs[k] * flowvars[k]
                        for k in range(probdata.m))
   design_cost = quicksum(designcosts[k] * designvars[k]
                          if designvars[k] is not None else 0
                          for k in range(len(designvars)))
   expression = flow_cost + design_cost
   sense = "minimize"

   return expression, sense


def tightenFlowVariableBounds(model: Model, probdata: Probdata, vars: Variables, conss: Constraints) -> None:
   ''' tighten bounds for flow variables based on underlying graph by propagating current upper bounds '''

   print(" - tightening flow variable bounds")

   flowvars = vars.flowvars
   designvars = vars.designvars

   lbs = [var.getLbGlobal() for var in flowvars]
   oldubs = [var.getUbGlobal() for var in flowvars]
   ubs = [ min(oldubs[k], designvars[index].getUbGlobal()) for k, index in enumerate(probdata.edgeindex) ]

   nodeindex = {v: i for i, v in enumerate(probdata.nodes)}

   for it in range(probdata.m):
      newubs = ubs.copy()
      newlbs = ubs.copy()
      # compute outgoing sum per vertex
      maxoutflow = {node: 0 for node in probdata.nodes}
      minoutflow = {node: 0 for node in probdata.nodes}
      for i, (u, _) in enumerate(zip(probdata.sources, probdata.targets)):
         maxoutflow[u] += ubs[i]
         minoutflow[u] += lbs[i]

      # update each arc
      for i, (u, v, eff) in enumerate(zip(probdata.sources, probdata.targets, probdata.effs)):
         if model.isLE(probdata.supplies[nodeindex[v]], 0.0):
            assert( model.isGE(maxoutflow[v], 0.0) )

            newubs[i] = min(ubs[i], (maxoutflow[v] - probdata.supplies[nodeindex[v]] ) / eff)

         maxinflow = sum( mu * var.getUbGlobal()
                         for source, target, mu, var in zip(probdata.sources, probdata.targets, probdata.effs, flowvars)
                         if target == v and not source == u)

         newlbs[i] = max(lbs[i], (minoutflow[v] - probdata.supplies[nodeindex[v]] - maxinflow ) / eff )

      # check convergence
      ubdiff = max(abs(a - b) for a, b in zip(ubs, newubs))
      lbdiff = max(abs(a - b) for a, b in zip(lbs, newlbs))
      ubs = newubs
      lbs = newlbs
      if max(lbdiff, ubdiff) < 1e-3:
         break
   else:
      print(f"Warning: did not converge within {probdata.m} iterations")

   { model.tightenVarUb(var, newub) for var, newub in zip(flowvars, ubs) }
   { model.tightenVarLb(var, newlb) for var, newlb in zip(flowvars, lbs) }

   return


def computePrimalObjUb(probdata: Probdata, costvals: list, designcostvals: list) -> float:
   ''' compute optimal solution of primal problem '''

   model = Model()
   vars = Variables()
   conss = Constraints()

   # do not run with infinite objective coefficient
   if any( [model.isInfinity(val) for val in costvals + designcostvals] ):
      return model.infinity()

   # primal problem
   createVarsNominal(model, probdata, vars, conss)
   createConssNominal(model, probdata, vars, conss)

   # primal obj
   objective, sense = createPrimalObjectiveExpression(probdata, vars, costvals, designcostvals)
   model.setObjective(objective, sense)

   model.setIntParam('display/verblevel', 0)
   model.hideOutput()
   model.setParam('numerics/feastol', 1e-3)
   model.setParam('numerics/dualfeastol', 1e-3)
   try:
      model.optimize()
   except Exception:
      return model.infinity()

   val = model.getSolObjVal(model.getBestSol())

   return val


def createNominalPrimalProblem(model: Model, probdata: Probdata) -> tuple[Variables, Constraints]:
   ''' creates variables and constraints for nominal problem '''

   print("creating nominal problem...")
   start = time.time()

   vars = Variables()
   conss = Constraints()

   # create vars and conss
   createVarsNominal(model, probdata, vars, conss)
   createConssNominal(model, probdata, vars, conss)
   objective, sense = createPrimalObjectiveExpression(probdata, vars, costs=probdata.costs, designcosts=probdata.nwdcosts)

   model.setObjective(objective, sense)

   print(f"... done - ({time.time() - start:.2f}s)\n")

   return vars, conss


def solveSCIPModel(model: Model):
   ''' solve given scip problem and return solution '''

   print("solving scip problem...")
   start = time.time()

   print(f"Number of variables: \t{model.getNVars()}")
   print(f"Number of constraints: \t{model.getNConss()}")

   model.setIntParam('display/verblevel', 5)

   model.setParam('numerics/feastol', 1e-3)
   model.setParam('numerics/dualfeastol', 1e-3)
   model.setParam('numerics/epsilon', 1e-5)
   model.setParam('constraints/SOS1/sosconsprop', True)
   model.setParam('constraints/SOS1/boundcutsfromsos1', True)

   model.writeParams(comments=False)
   print("\nChanged settings:")
   with open("param.set") as f:
      print(f.read())
   model.writeProblem()

   model.presolve()
   model.writeProblem("model_trans.cip", trans=True)

   model.optimize()

   sol = model.getBestSol()
   model.writeSol(sol)

   model.writeStatistics("statistics.txt")
   model.printStatistics()

   print(f"... done - ({time.time() - start:.2f}s)\n")
   return sol
