"""
This file is part of the program RODES:
Robust Optimization for the Design of Energy Systems

Content: functions to create bilevel model in pyscipopt
- Strong Duality
- Complementarity
- Value function

Year: 2025-2026

Authors: Jonas Alker,
         Henri Lefebvre
"""

import time
import sys, os
from contextlib import contextmanager
from pyscipopt import Model, quicksum, SCIP_PARAMSETTING
from probdata import Probdata, LeaderConstraint, FollowerConstraint, Norm, Variables, Constraints

from generate_primal import createVarsNominal, createConssNominal, createPrimalObjectiveExpression, createNominalPrimalProblem
from generate_dual import createDualVariables, createDualConstraints, createDualObjectiveExpression
from graph import LARGE_SUPPLY


DEFAULT_BIG_M = 1e12


@contextmanager
def suppress_print():
    """Suppress all print statements within the context."""
    # Save the current stdout/stderr
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    try:
        # Redirect to null device
        sys.stdout = open(os.devnull, 'w')
        sys.stderr = open(os.devnull, 'w')
        yield
    finally:
        # Restore stdout/stderr
        sys.stdout.close()
        sys.stderr.close()
        sys.stdout = old_stdout
        sys.stderr = old_stderr


def createBilevelLeaderCostVariables(model: Model, probdata: Probdata, vars: Variables, conss: Constraints) -> None:
   ''' creates cost variables and adds them to model '''

   costvars = [ model.addVar(name="cost_"+source+"_"+target, vtype="C", lb=0.0, ub=model.infinity())
               for source, target in zip(probdata.sources, probdata.targets) ]
   vars.costvars = costvars

   print(f" - created {len(costvars)} cost variables")
   return


def createBilevelLeaderDesigncostVariables(model: Model, probdata: Probdata, vars: Variables, conss: Constraints) -> None:
   ''' creates cost variables and adds them to model '''

   designcostvars = [ model.addVar(name=f"Dcost_" + probdata.edgenames[k], vtype="C", lb=0.0, ub=model.infinity())
                      if not probdata.unconstrained[k] else None
                      for k, nwdcost in enumerate(probdata.nwdcosts) ]
   vars.designcostvars = designcostvars

   print(f" - created {sum([var is not None for var in designcostvars])} designcost variables")
   return


def createBilevelLeaderObjective(model: Model, probdata: Probdata, vars: Variables, conss: Constraints) -> None:
   ''' creates bilevel objective and adds it to model, currently supports linf and l2 norm '''

   costvars = vars.costvars
   designcostvars = vars.designcostvars

   objective = model.addVar(name="objective", lb=-model.infinity(), ub=model.infinity())
   model.setObjective(objective, sense = "minimize")

   objvars = []

   obj_constr = list()

   if probdata.norm == Norm.L2:
      flowsum = quicksum( (costvars[k] - probdata.costs[k]) * (costvars[k] - probdata.costs[k]) for k, source in enumerate(probdata.sources))
      designsum = quicksum( (designcostvars[k] - nwdcost) * (designcostvars[k] - nwdcost)
                           if designcostvars[k] is not None else 0.0
                           for k, nwdcost in enumerate(probdata.nwdcosts))
      obj_constr += [model.addCons(objective >= flowsum + designsum, name="objective")]

   elif probdata.norm == Norm.L1:
      objvars += [ model.addVar(name=f"obj_c_{k}") for k, source in enumerate(probdata.sources) ]
      objvars += [ model.addVar(name=f"obj_d_{k}")
                  if designcostvars[k] is not None else None
                  for k, nwdcost in enumerate(probdata.nwdcosts) ]
      flowsum = quicksum( abs(costvars[k] - probdata.costs[k]) for k, source in enumerate(probdata.sources))
      designsum = quicksum( abs(designcostvars[k] - nwdcost)
                           if designcostvars[k] is not None else 0.0
                           for k, nwdcost in enumerate(probdata.nwdcosts))
      obj_constr += [model.addCons(objective >= flowsum + designsum, name="objective")]

   elif probdata.norm == Norm.LINF:
         obj_constr += [model.addCons(objective >= costvars[k] - cost, name=f"objective_c{k}.1") for k, cost in enumerate(probdata.costs)]
         obj_constr += [model.addCons(objective >= cost - costvars[k], name=f"objective_c{k}.2") for k, cost in enumerate(probdata.costs)]

         obj_constr += [model.addCons(objective >= designcostvars[k] - nwdcost, name=f"objective_d{k}.1")
                        if designcostvars[k] is not None else None
                        for k, nwdcost in enumerate(probdata.nwdcosts)]
         obj_constr += [model.addCons(objective >= nwdcost - designcostvars[k], name=f"objective_d{k}.2")
                        if designcostvars[k] is not None else None
                        for k, nwdcost in enumerate(probdata.nwdcosts)]
   else:
      raise AttributeError("Unknown norm: " + str(probdata.norm))

   vars.objective = objective
   conss.objectiveconss = obj_constr

   return


def createComplementarityForFlowConstraints(model: Model, probdata: Probdata, vars: Variables, conss: Constraints) -> None:
   ''' creates complementarity constraint for flow conservation constraint and adds it to model

   by default the bilinear formulation is used, alternatively a big M formulation can be used
   '''

   flowvars = vars.flowvars
   alphavars = vars.alphavars

   auxvars = dict()
   compl_conss = list()

   for node, supply in zip(probdata.nodes, probdata.supplies):

      if model.isLE(supply, 0.0) or model.isGE(supply, LARGE_SUPPLY):
         auxvars[node] = None
         continue

      outflow = quicksum(flowvars[k] for k, source in enumerate(probdata.sources) if source == node)
      inflow = quicksum(probdata.effs[k] * flowvars[k] for k, target in enumerate(probdata.targets) if target == node)

      if probdata.use_big_M:
         auxiliary_variable = model.addVar(vtype = 'B')
         auxvars[node] = auxiliary_variable

         maxinflow = sum(var.getUbGlobal() for var, target in zip(flowvars, probdata.targets) if target == node)
         maxub = max( alphavars[node].getUbGlobal(), supply + maxinflow )
         M = min(DEFAULT_BIG_M, maxub)

         compl_conss.append(model.addCons(M * auxiliary_variable >= alphavars[node], name=f"compl_flcons_1_{node}"))
         compl_conss.append(model.addCons(M * (1 - auxiliary_variable) >= supply - (outflow - inflow), name=f"compl_flcons_2_{node}"))
      elif probdata.use_SOS1:
         auxiliary_variable = model.addVar(vtype = 'C')
         auxvars[node] = auxiliary_variable

         compl_conss.append(model.addCons(supply - (outflow - inflow) == auxiliary_variable, name=f"compl_flcons_auxvar_{node}"))


         weights = [1, 1]
         compl_conss.append(model.addConsSOS1([auxiliary_variable, alphavars[node]], weights=weights, name=f"compl_flcons_{node}"))

      else:
         auxvars[node] = None
         compl_conss.append(model.addCons((supply - (outflow - inflow)) * alphavars[node] <= 0, name=f"compl_flcons{node}"))

   vars.KKTflowauxvars = auxvars
   conss.KKTflowconss = compl_conss

   if probdata.use_big_M:
      print(f" - created {2 * len(probdata.nodes)} big_M flowcons complementarity constraints")
   else:
      print(f" - created {len(probdata.nodes)} flowcons complementarity constraints")
   return


def createComplementarityForCapacityConstraints(model: Model, probdata: Probdata, vars: Variables, conss: Constraints) -> None:
   ''' creates complementarity constraint for capacity constraint and adds it to model

   by default the bilinear formulation is used, alternatively a big M formulation can be used
   '''

   flowvars = vars.flowvars
   designvars = vars.designvars
   betavars = vars.betavars

   auxvars = list()
   compl_conss = list()

   if probdata.use_big_M:
      for k, index in enumerate(probdata.edgeindex):
         if probdata.unconstrained[index]:
            auxvars.append(None)
            continue
         auxiliary_variable = model.addVar(vtype = 'B')
         auxvars.append(auxiliary_variable)

         maxub = max( betavars[k].getUbGlobal(), designvars[index].getUbGlobal() )
         M = min(DEFAULT_BIG_M, maxub)

         compl_conss.append(model.addCons(M * auxiliary_variable >= betavars[k], name=f"compl_cap_1_{k}"))
         compl_conss.append(model.addCons(M * (1 - auxiliary_variable) >= designvars[index] - flowvars[k], name=f"compl_cap_2_{k}"))
      print(f" - created {2 * len(probdata.edgeindex)} big_M capacity complementarity constraints")

   elif probdata.use_SOS1:
      for k, index in enumerate(probdata.edgeindex):
         if probdata.unconstrained[index]:
            auxvars.append(None)
            continue
         auxiliary_variable = model.addVar(vtype = 'C')
         auxvars.append(auxiliary_variable)

         compl_conss.append(model.addCons(designvars[index] - flowvars[k] == auxiliary_variable, name=f"compl_cap_auxvar_{k}"))

         weights = [100, 100]
         compl_conss.append(model.addConsSOS1([auxiliary_variable, betavars[k]], weights=weights, name=f"compl_cap_{k}"))
   else:
      auxvars = [None for index in probdata.edgeindex]
      compl_conss += [model.addCons((designvars[index] - flowvars[k]) * betavars[k] <= 0, name=f"compl_cap{k}")
                      if designvars[index] is not None else None
                      for k, index in enumerate(probdata.edgeindex) ]
      print(f" - created {len(compl_conss)} non-negativity complementarity constraints")

   vars.KKTcapauxvars = auxvars
   conss.KKTcapconss = compl_conss

   return


def createComplementarityForFlowvarsConstraints(model: Model, probdata: Probdata, vars: Variables, conss: Constraints):
   ''' creates complementarity constraint for flow variables and adds it to model

   by default the bilinear formulation is used, alternatively a big M formulation can be used
   '''

   flowvars = vars.flowvars
   alphavars = vars.alphavars
   betavars = vars.betavars
   costvars = vars.costvars

   auxvars = list()
   compl_conss = list()

   if probdata.use_big_M:
      for k, (u, v, mu, cost) in enumerate(zip(probdata.sources, probdata.targets, probdata.effs, costvars)):
         auxiliary_variable = model.addVar(vtype = 'B')
         auxvars.append(auxiliary_variable)

         if betavars[k] is not None:
            maxub = max( flowvars[k].getUbGlobal(), cost.getUbGlobal() - (mu * alphavars[v].getLbGlobal() - alphavars[u].getUbGlobal() - betavars[k].getUbGlobal()) )
         else:
            maxub = max( flowvars[k].getUbGlobal(), cost.getUbGlobal() - (mu * alphavars[v].getLbGlobal() - alphavars[u].getUbGlobal()) )
         M = min(DEFAULT_BIG_M, maxub)

         beta = betavars[k] if betavars[k] is not None else 0.0

         compl_conss.append(model.addCons(M * auxiliary_variable >= flowvars[k], name=f"compl_flowvar_1_{k}"))
         compl_conss.append(model.addCons(M * (1 - auxiliary_variable) >= (cost - (mu * alphavars[v] - alphavars[u] - beta)), name=f"compl_flowvar_2_{k}"))
      print(f" - created {2 * len(probdata.sources)} big_M flow variables complementarity constraints")

   elif probdata.use_SOS1:
      for k, (u, v, mu, cost) in enumerate(zip(probdata.sources, probdata.targets, probdata.effs, costvars)):
         auxiliary_variable = model.addVar(vtype = 'C')
         auxvars.append(auxiliary_variable)

         beta = betavars[k] if betavars[k] is not None else 0.0

         compl_conss.append(model.addCons(cost - (mu * alphavars[v] - alphavars[u] - beta) == auxiliary_variable, name=f"compl_flowvar_auxvar_{k}"))

         weights = [10, 10]
         compl_conss.append(model.addConsSOS1([auxiliary_variable, flowvars[k]], weights=weights, name=f"compl_flowvar_{k}"))
   else:
      auxvars = [None for src in probdata.sources]
      compl_conss += [ model.addCons(flowvars[k] * (cost - (mu * alphavars[v] - alphavars[u] - betavars[k])) <= 0, name=f"compl_flowvar{k}")
                      if betavars[k] is not None else
                      model.addCons(flowvars[k] * (cost - (mu * alphavars[v] - alphavars[u])) <= 0, name=f"compl_flowvar{k}")
                      for k, (u, v, mu, cost) in enumerate(zip(probdata.sources, probdata.targets, probdata.effs, costvars))]
      print(f" - created {len(compl_conss)} flow variables complementarity constraints")

   vars.KKTflowvarauxvars = auxvars
   conss.KKTflowvarconss = compl_conss

   return


def createComplementarityForDesignvarsConstraints(model: Model, probdata: Probdata, vars: Variables, conss: Constraints) -> None:
   ''' creates complementarity constraint for design variables and adds it to model

   by default the bilinear formulation is used, alternatively a big M formulation can be used
   '''

   designvars = vars.designvars
   designcostvars = vars.designcostvars
   betavars = vars.betavars

   auxvars = [None for _ in range(probdata.ndesign)]
   compl_conss = list()

   # Constraint: sum_{a: e(a) = e} -beta_a <= d_e for each design edge e
   from collections import defaultdict
   edge_to_arcs = defaultdict(list)
   for arc_index, edge_index in enumerate(probdata.edgeindex):
      edge_to_arcs[edge_index].append(arc_index)

   for e, arc_indices in edge_to_arcs.items():
      if probdata.unconstrained[e]:
         continue
      betavarsum = quicksum(betavars[k] for k in arc_indices)
      minbetavarsum = sum(betavars[k].getLbGlobal() for k in arc_indices)

      if probdata.use_big_M:
         auxiliary_variable = model.addVar(vtype = 'B')
         auxvars[e] = auxiliary_variable

         maxub = max( designvars[e].getUbGlobal(), designcostvars[e].getUbGlobal() - minbetavarsum )
         M = min(DEFAULT_BIG_M, maxub)

         compl_conss.append(model.addCons(M * auxiliary_variable >= designvars[e], name=f"compl_Dvar_1_{e}"))
         compl_conss.append(model.addCons(M * (1 - auxiliary_variable) >= designcostvars[e] - betavarsum, name=f"compl_Dvar_2_{e}"))
      elif probdata.use_SOS1:
         auxiliary_variable = model.addVar(vtype = 'C')
         auxvars[e] = auxiliary_variable

         compl_conss.append(model.addCons(designcostvars[e] - betavarsum == auxiliary_variable, name=f"compl_Dvar_auxvar_{e}"))

         weights = [1000, 1000]
         compl_conss.append(model.addConsSOS1([auxiliary_variable, designvars[e]], weights=weights, name=f"compl_Dvar_{e}"))
      else:
         compl_conss.append(model.addCons(designvars[e] * (designcostvars[e] - betavarsum) <= 0, name=f"compl_Dvar{e}"))

   if probdata.use_big_M:
      print(f" - created {2 * len(probdata.edgeindex)} big_M design variables complementarity constraints")
   else:
      print(f" - created {len(probdata.edgeindex)} design variables complementarity constraints")

   vars.KKTdesignvarauxvars = auxvars
   conss.KKTdesignvarconss = compl_conss

   return


def createLeaderConstraint(model: Model, probdata: Probdata, vars: Variables, conss: Constraints) -> None:
   ''' creates follower constraint based on given parameter'''

   costvars = vars.costvars
   designcostvars = vars.designcostvars
   leaderconss = []

   match probdata.leader_constraint:
      case LeaderConstraint.ONLY_DESIGN_BOILER:
         # fix operational costs
         leaderconss += [ model.addCons(var == cost, name="leader_"+ var.name)
                         for var, cost in zip(costvars, probdata.costs) ]
         # fix every other design cost
         leaderconss += [ model.addCons(var == cost, name="leader_"+ var.name)
                         if var.name != "Dcost_Natural_gas_Hot_water" else None
                         for var, cost in zip(designcostvars, probdata.nwdcosts)
                         if var is not None ]

         print(" - created leader constraints to only control design cost of boiler")

      case LeaderConstraint.ONLY_DESIGN_HEATPUMP:
         # fix operational costs
         leaderconss += [ model.addCons(var == cost, name="leader_"+ var.name)
                         for var, cost in zip(costvars, probdata.costs) ]
         # fix every other design cost
         leaderconss += [ model.addCons(var == cost, name="leader_"+ var.name)
                         if var.name != "Dcost_Electricity_Hot_water" else None
                         for var, cost in zip(designcostvars, probdata.nwdcosts)
                         if var is not None ]

         print(" - created leader constraints to only control design cost of heatpump")

      case LeaderConstraint.ONLY_DESIGN_STORAGE:
         # fix operational costs
         leaderconss += [ model.addCons(var == cost, name="leader_"+ var.name)
                         for var, cost in zip(costvars, probdata.costs) ]
         # fix every other design cost
         leaderconss += [ model.addCons(var == cost, name="leader_"+ var.name)
                         if var.name != "Dcost_Hot_water_storage_in_Hot_water_storage_out" else None
                         for var, cost in zip(designcostvars, probdata.nwdcosts)
                         if var is not None ]

         print(" - created leader constraints to only control design cost of hot water storage")

      case LeaderConstraint.ONLY_DESIGN_BOILER_HEATPUMP:
         # fix operational costs
         leaderconss += [ model.addCons(var == cost, name="leader_"+ var.name)
                         for var, cost in zip(costvars, probdata.costs) ]
         # fix every other design cost
         leaderconss += [ model.addCons(var == cost, name="leader_"+ var.name)
                         if var.name not in ["Dcost_Electricity_Hot_water", "Dcost_Natural_gas_Hot_water"] else None
                         for var, cost in zip(designcostvars, probdata.nwdcosts)
                         if var is not None ]

         print(" - created leader constraints to only control design cost of boiler and heatpump")

      case LeaderConstraint.ALL_DESIGN:
         # fix operational costs
         leaderconss += [ model.addCons(var == cost, name="leader_"+ var.name)
                         for var, cost in zip(costvars, probdata.costs) ]
         # fix design cost of "artificial" edges, i.e., edges with designcost 0
         leaderconss += [ model.addCons(var == cost, name="leader_"+ var.name)
                         if model.isZero(cost) else None
                         for var, cost in zip(designcostvars, probdata.nwdcosts)
                         if var is not None ]

         print(" - created leader constraints to control design costs of all design decisions")

      case LeaderConstraint.ALL_COST:
         # fix operational costs of "artificial" arcs, i.e., arcs with cost 0
         leaderconss += [ model.addCons(var == cost, name="leader_"+ var.name)
                         for var, cost in zip(costvars, probdata.costs)
                         if model.isZero(cost) ]
         # fix design cost of "artificial" edges, i.e., edges with designcost 0
         leaderconss += [ model.addCons(var == cost, name="leader_"+ var.name)
                         if model.isZero(cost) else None
                         for var, cost in zip(designcostvars, probdata.nwdcosts)
                         if var is not None ]

         print(" - created leader constraints to control design costs of all conversion processes")

      case LeaderConstraint.ONLY_ELECTRICITY:
         # fix operational costs of all arcs, that do not represent electricity buying price
         leaderconss += [ model.addCons(var == cost, name="leader_"+ var.name)
                         for var, src, trgt, cost in zip(costvars, probdata.sources, probdata.targets, probdata.costs)
                         if "Power_Grid_input" not in src and "Electricity" not in trgt ]
         # fix all design cost of
         leaderconss += [ model.addCons(var == cost, name="leader_"+ var.name)
                         for var, cost in zip(designcostvars, probdata.nwdcosts)
                         if var is not None ]

         print(" - created leader constraints to control design costs of buying electricity from grid")

      case LeaderConstraint.ONLY_GAS:
         # fix operational costs of all arcs, that do not represent gas buying price
         leaderconss += [ model.addCons(var == cost, name="leader_"+ var.name)
                         for var, src, trgt, cost in zip(costvars, probdata.sources, probdata.targets, probdata.costs)
                         if "Natural_Gas_input" not in src and "Natural_gas" not in trgt ]
         # fix all design cost of
         leaderconss += [ model.addCons(var == cost, name="leader_"+ var.name)
                         for var, cost in zip(designcostvars, probdata.nwdcosts)
                         if var is not None ]

         print(" - created leader constraints to control design costs of buying gas from grid")
      case _:
         raise ValueError(f"case not implemented: {probdata.follower_constraint}")

   conss.leaderconss = leaderconss
   return


def createHeatpumpFollowerConstraints(model: Model, probdata: Probdata, vars: Variables, conss: Constraints) -> None:
   ''' creates leader constraint forbidding the usage of a Heatpump completely '''

   designvars = vars.designvars

   followerconss = [ model.addCons(var == 0.0, name="follower_"+ var.name)
                    if var.name == "D_Electricity_Hot_water" else None
                    for var in designvars
                    if var is not None ]

   conss.followerconss = followerconss
   print(" - created follower constraint forbidding Heatpump")
   return


def createBoilerFollowerConstraints(model: Model, probdata: Probdata, vars: Variables, conss: Constraints) -> None:
   ''' creates follower constraint forbidding the usage of a Boiler completely '''

   designvars = vars.designvars

   followerconss = [ model.addCons(var == 0.0, name="follower_"+ var.name)
                    if var.name == "D_Natural_gas_Hot_water" else None
                    for var in designvars
                    if var is not None ]

   conss.followerconss = followerconss
   print(" - created follower constraint forbidding Boiler")
   return


def createWaterStorageFollowerConstraints(model: Model, probdata: Probdata, vars: Variables, conss: Constraints) -> None:
   ''' creates follower constraint forbidding the usage of a Hot Water storage completely '''

   designvars = vars.designvars

   followerconss = [ model.addCons(var == 0.0, name="follower_"+ var.name)
                    if var.name == "D_Hot_water_storage_in_Hot_water_storage_out" else None
                    for var in designvars
                    if var is not None ]

   conss.followerconss = followerconss
   print(" - created follower constraint forbidding Hot Water Storage")
   return


def createSparsityFollowerConstraints(model: Model, probdata: Probdata, vars: Variables, conss: Constraints) -> None:
   ''' creates leader constraint forbidding the usage of a Heatpump completely '''

   flowvars = vars.flowvars

   nominal = Model()
   nominal.setIntParam('display/verblevel', 0)
   nominal.hideOutput()

   with suppress_print():
      nominalvars, _ = createNominalPrimalProblem(nominal, probdata)
      nominal.optimize()

   sol = nominal.getBestSol()
   nominalflow = nominalvars.flowvars

   # collect flowvars that are positive in nominal solution
   consvars = [ flow for flow, nomflow in zip(flowvars, nominalflow)
               if model.isPositive(nominal.getSolVal(sol, nomflow)) ]
   cardinality = len(consvars)

   gamma = probdata.minflowswitches
   cardval = (1.0 - gamma) * cardinality

   assert( cardinality > 0 ) # if there is a demand, zero is not feasible

   followerconss = model.addConsCardinality(consvars, cardval, name="follower_sparsity")
   model.setParam("presolving/donotaggr", True)

   conss.followerconss = followerconss
   print(f" - created follower constraint allowing at most {(1.0 - gamma) * 100}% of used flow variables [{cardval}/{cardinality}]")
   return


def createFollowerConstraint(model: Model, probdata: Probdata, vars: Variables, conss: Constraints) -> None:
   ''' creates follower constraint based on given parameter'''

   match probdata.follower_constraint:
      case FollowerConstraint.NO_BOILER:
         createBoilerFollowerConstraints(model, probdata, vars, conss)
      case FollowerConstraint.NO_HEATPUMP:
         createHeatpumpFollowerConstraints(model, probdata, vars, conss)
      case FollowerConstraint.NO_STORAGE:
         createWaterStorageFollowerConstraints(model, probdata, vars, conss)
      case FollowerConstraint.SPARSITY:
         createSparsityFollowerConstraints(model, probdata, vars, conss)
      case _:
         raise ValueError(f"case not implemented: {probdata.follower_constraint}")

   return


def createBilevelDebugSetup(model: Model, probdata: Probdata, vars: Variables, conss: Constraints) -> None:
   ''' fix the costs to their nominal value and set dual objective for debugging '''

   costvars = vars.costvars
   designcostvars = vars.designcostvars

   model.setObjective(*createDualObjectiveExpression(model, probdata, vars))

   for k, source in enumerate(probdata.sources):
      model.addCons(costvars[k] == probdata.costs[k])
   for k, costs in enumerate(probdata.nwdcosts):
      model.addCons(designcostvars[k] == costs)

   print(" - fixed cost vars to nominal values")
   print(" - using dual objective function")

   return


def writeCostChanges(model, probdata, sol, vars: Variables, outputfile="cost_changes.sol") -> None:
   ''' write changes in objective to outputfile '''

   costvars = vars.costvars
   designcostvars = vars.designcostvars

   with open(outputfile, "w") as file:
      file.write(f"objective value: {model.getSolObjVal(sol)}\n")

      file.write("\nChanges in design costs:\n")
      for k, (e, descost) in enumerate(zip(probdata.edgenames, probdata.nwdcosts)):
         if probdata.unconstrained[k]:
            continue
         descostvar = model.getSolVal(sol, designcostvars[k]) if designcostvars is not None else descost

         descost = descost / probdata.kilowatt * probdata.euro
         descostvar = descostvar / probdata.kilowatt * probdata.euro
         if not model.isZero(descost - descostvar):
            file.write(f"{e}: old: {descost} €/kW, new: {descostvar}€/kW\n")

      file.write("\nChanges in operative costs:\n")
      for k, (u, v, cost) in enumerate(zip(probdata.sources, probdata.targets, probdata.costs)):
         costvar = model.getSolVal(sol, costvars[k]) if costvars is not None else cost

         cost = cost / probdata.kilowatt * probdata.euro
         costvar = costvar / probdata.kilowatt * probdata.euro
         if not model.isZero(cost - costvar):
            file.write(f"{u}, {v}: old: {cost}€/kWh, new: {costvar}€/kWh\n")

   return


def computeBilevelObjUb(probdata: Probdata) -> float:
   ''' tighten leader variable bounds by running primal heuristic on problem '''

   model = Model()

   vars, conss = createBilevelProblemByStrongDualityReformulation(model, probdata)

   model.setIntParam('display/verblevel', 0)
   model.setParam('numerics/feastol', 1e-9)
   model.setParam('numerics/dualfeastol', 1e-9)
   model.setParam('limits/nodes', 1)
   model.setHeuristics(SCIP_PARAMSETTING.AGGRESSIVE)
   model.optimize()

   val = model.getSolObjVal(model.getBestSol())

   return val


def createCycleCons(model, probdata, vars):
   ''' craete cycle constraints '''
   from presolvers import find_cycle_containing_arc
   #costlbs = [var.getLbGlobal() for var in vars.costvars]
   costlbs = probdata.costs
   assert( all([model.isGE(costlb, 0.0) for costlb in costlbs]) )

   nconsadded = 0

   for arc, costlb in enumerate(costlbs):
      if model.isZero(costlb):
         continue

      cycle = find_cycle_containing_arc(probdata.sources, probdata.targets, arc)

      if cycle is None: # no cycle was found
         continue

      consvars = [ vars.flowvars[cyclearc] for cyclearc in cycle ]
      model.addConsCardinality(consvars, len(consvars) - 1, name=f"cycle_{arc}", initial=True, enforce=True, check=True)
      nconsadded += 1

   # Currently, consCardinality may not work properly, if variables are aggregated.
   # This especially happens when two variables within the same cardinality constraint are aggregated (which may happpen within our cycle constraint).
   if nconsadded > 0:
      model.setParam("presolving/donotaggr", True)
   return


def createBilevelProblemByStrongDualityReformulation(model: Model, probdata: Probdata, cyclecons=False):
   ''' creates bilevel problem with strong duality reformulation '''

   print("creating nominal primal-dual problem...")
   start = time.time()

   vars = Variables()
   conss = Constraints()

   # Leader variables
   createBilevelLeaderCostVariables(model, probdata, vars, conss)
   createBilevelLeaderDesigncostVariables(model, probdata, vars, conss)

   # Follower primal variables and constraints
   createVarsNominal(model, probdata, vars, conss)
   createConssNominal(model, probdata, vars, conss)

   # Follower dual variables and constraints
   createDualVariables(model, probdata, vars, conss)
   createDualConstraints(model, probdata, vars, conss, vars.costvars, vars.designcostvars)

   # Strong-duality constraint
   primal_objective, primal_sense = createPrimalObjectiveExpression(probdata, vars, vars.costvars, vars.designcostvars)
   dual_objective, dual_sense = createDualObjectiveExpression(model, probdata, vars)
   model.addCons(primal_objective <= dual_objective)

   if probdata.leader_constraint == LeaderConstraint.DEBUG:
      createBilevelDebugSetup(model, probdata, vars, conss)
   else:
      # leader constraint
      createLeaderConstraint(model, probdata, vars, conss)
      createFollowerConstraint(model, probdata, vars, conss)

      createBilevelLeaderObjective(model, probdata, vars, conss)

   if cyclecons:
      createCycleCons(model, probdata, vars)

   print(f"... done - ({time.time() - start:.2f}s)\n")

   return vars, conss


def createBilevelProblemByKKTReformulation(model: Model, probdata: Probdata, strong_dual=False, cyclecons=False):
   ''' creates bilevel problem with KKT reformulation '''

   print("creating nominal primal-dual problem...")
   start = time.time()

   vars = Variables()
   conss = Constraints()

   # leader
   createBilevelLeaderCostVariables(model, probdata, vars, conss)
   createBilevelLeaderDesigncostVariables(model, probdata, vars, conss)

   # primal
   createVarsNominal(model, probdata, vars, conss)
   createConssNominal(model, probdata, vars, conss)

   # dual
   createDualVariables(model, probdata, vars, conss)
   createDualConstraints(model, probdata, vars, conss, vars.costvars, vars.designcostvars)

   if probdata.leader_constraint == LeaderConstraint.DEBUG:
      createBilevelDebugSetup(model, probdata, vars, conss)
   else:
      # leader constraint
      createLeaderConstraint(model, probdata, vars, conss)
      createFollowerConstraint(model, probdata, vars, conss)

      createBilevelLeaderObjective(model, probdata, vars, conss)

   # complementarity conditions
   createComplementarityForFlowConstraints(model, probdata, vars, conss)
   createComplementarityForCapacityConstraints(model, probdata, vars, conss)
   createComplementarityForFlowvarsConstraints(model, probdata, vars, conss)
   createComplementarityForDesignvarsConstraints(model, probdata, vars, conss)

   if cyclecons:
      createCycleCons(model, probdata, vars)

   if strong_dual:
      # Strong-duality constraint
      primal_objective, primal_sense = createPrimalObjectiveExpression(probdata, vars, vars.costvars, vars.designcostvars)
      dual_objective, dual_sense = createDualObjectiveExpression(model, probdata, vars)
      model.addCons(primal_objective <= dual_objective)

   print(f"... done - ({time.time() - start:.2f}s)\n")

   return vars, conss


def createBilevelProblemByValueReformulation(model: Model, probdata: Probdata):
   ''' creates bilevel problem with value function reformulation '''

   print("creating bilevel problem (value function reformulation)...")
   start = time.time()

   vars = Variables()
   conss = Constraints()

   # Leader variables
   createBilevelLeaderCostVariables(model, probdata, vars, conss)
   createBilevelLeaderDesigncostVariables(model, probdata, vars, conss)

   # Follower primal variables and constraints
   createVarsNominal(model, probdata, vars, conss)
   createConssNominal(model, probdata, vars, conss)

   # value function constraints
   vars.primalobjval = model.addVar("primal_obj", vtype="C")
   primal_objective, primal_sense = createPrimalObjectiveExpression(probdata, vars, vars.costvars, vars.designcostvars)
   model.addCons(primal_objective == vars.primalobjval, name="followerobj")

   if probdata.leader_constraint == LeaderConstraint.DEBUG:
      createBilevelDebugSetup(model, probdata, vars, conss)
   else:
      # leader constraint
      createLeaderConstraint(model, probdata, vars, conss)
      createFollowerConstraint(model, probdata, vars, conss)

      createBilevelLeaderObjective(model, probdata, vars, conss)

   print(f"... done - ({time.time() - start:.2f}s)\n")

   return vars, conss
