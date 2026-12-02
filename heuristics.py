"""
This file is part of the program RODES:
Robust Optimization for the Design of Energy Systems

Content: Heuristics for TP
- Strongdual - builds strong duality reformulation and runs ipopt
- Follower - solves follower problem on desired set with nominal solution and solves leader problem afterwards
- LPLeader - solves bilevel problem with fixed leader vars based on current LP solution - bilevel problem becomes linear

Year: 2025-2026

Author: Jonas Alker
"""

from pyscipopt import Model, Heur, SCIP_RESULT, SCIP_PARAMSETTING, SCIP_STAGE
from generate_primal_dual import createNominalPrimalDualProblem
from probdata import FollowerConstraint, LeaderConstraint, Probdata, Variables
from generate_bilevel import createBilevelProblemByKKTReformulation, createFollowerConstraint, suppress_print, createBilevelProblemByStrongDualityReformulation
from graph import LARGE_SUPPLY

from check_sol import checkSolKKT, checkSolPrimalConss, checkSolDualConss, checkSolStrongDuality



def isFeasGE(model: Model, val1: float, val2: float) -> bool:
   feastol = model.feastol()

   return val1 >= val2 - feastol


def setAuxValsFlowCompl(model: Model, probdata: Probdata, sol, vars: Variables, sdsol, heurvars: Variables) -> None:
   ''' set compl cons auxiliary variable '''

   flowvars = heurvars.flowvars

   for node, supply in zip(probdata.nodes, probdata.supplies):

      if vars.KKTflowauxvars[node] is None:
         continue

      if model.isLE(supply, 0.0) or model.isGE(supply, LARGE_SUPPLY):
         continue

      outflow = sum(model.getSolVal(sdsol, flowvars[k])
                  for k, source in enumerate(probdata.sources) if source == node)
      inflow = sum(probdata.effs[k] * model.getSolVal(sdsol, flowvars[k])
                  for k, target in enumerate(probdata.targets) if target == node)

      primal_slack = supply - (outflow - inflow)
      assert( model.isGE(primal_slack, 0.0) )

      if probdata.use_big_M: # we have the conss: M * (1 - auxiliary_variable) >= supply - (outflow - inflow)
         auxiliary_variable = vars.KKTflowauxvars[node]

         if model.isFeasZero(primal_slack):
            model.setSolVal(sol, auxiliary_variable, 1)
         else:
            model.setSolVal(sol, auxiliary_variable, 0)

      elif probdata.use_SOS1: # auxvar is primal slack
         auxiliary_variable = vars.KKTflowauxvars[node]
         model.setSolVal(sol, auxiliary_variable, primal_slack)

      else: # no auxiliary variable in this formulation
         pass
   return

def setAuxValsCapCompl(model: Model, probdata: Probdata, sol, vars: Variables, sdsol, heurvars: Variables) -> None:
   ''' set capacity cons auxiliary variable '''

   flowvars = heurvars.flowvars
   designvars = heurvars.designvars

   for k, index in enumerate(probdata.edgeindex):

      if vars.KKTcapauxvars[k] is None:
         continue

      primal_slack = model.getSolVal(sdsol, designvars[index]) - model.getSolVal(sdsol, flowvars[k])
      assert( isFeasGE(model, primal_slack, 0.0) )

      if probdata.use_big_M: # we have the constraint: M * (1 - auxilary_variable) >= designvars[index] - flowvars[k]
         auxiliary_variable = vars.KKTcapauxvars[k]

         if model.isFeasZero(primal_slack):
            model.setSolVal(sol, auxiliary_variable, 1)
         else:
            model.setSolVal(sol, auxiliary_variable, 0)

      elif probdata.use_SOS1: # auxvar is primal slack
         auxiliary_variable = vars.KKTcapauxvars[k]
         model.setSolVal(sol, auxiliary_variable, primal_slack)

      else: # no auxiliary variable in this formulation
         pass
   return


def setAuxValsFlowvarCompl(model: Model, probdata: Probdata, sol, vars: Variables, sdsol, heurvars: Variables) -> None:
   ''' set flow variable auxiliary variable '''

   alphavars = heurvars.alphavars
   betavars = heurvars.betavars
   costvars = heurvars.costvars

   for k, (u, v, mu, cost) in enumerate(zip(probdata.sources, probdata.targets, probdata.effs, costvars)):

      if vars.KKTflowvarauxvars[k] is None:
         continue

      beta = model.getSolVal(sdsol, betavars[k]) if betavars[k] is not None else 0.0
      dual_slack = model.getSolVal(sdsol, cost) - ( mu * model.getSolVal(sdsol, alphavars[v]) - model.getSolVal(sdsol, alphavars[u]) - beta )

      assert( isFeasGE(model, dual_slack, 0.0) )

      if probdata.use_big_M: # we have the constraint: M * (1 - auxiliary_variable) >= (cost - (mu * alphavars[v] - alphavars[u] - betavars[k]))
         auxiliary_variable = vars.KKTflowvarauxvars[k]

         if model.isFeasZero(dual_slack):
            model.setSolVal(sol, auxiliary_variable, 1)
         else:
            model.setSolVal(sol, auxiliary_variable, 0)

      elif probdata.use_SOS1: # auxvar is primal slack
         auxiliary_variable = vars.KKTflowvarauxvars[k]
         model.setSolVal(sol, auxiliary_variable, dual_slack)

      else: # no auxiliary variable in this formulation
         pass

   return


def setAuxValsDesignvarCompl(model: Model, probdata: Probdata, sol, vars: Variables, sdsol, heurvars: Variables) -> None:
   ''' set design variable auxiliary variable '''

   designcostvars = heurvars.designcostvars
   betavars = heurvars.betavars

   # Constraint: sum_{a: e(a) = e} -beta_a <= d_e for each design edge e
   from collections import defaultdict
   edge_to_arcs = defaultdict(list)
   for arc_index, edge_index in enumerate(probdata.edgeindex):
      edge_to_arcs[edge_index].append(arc_index)

   for e, arc_indices in edge_to_arcs.items():

      if vars.KKTdesignvarauxvars[e] is None:
         continue

      betavarsum = sum(model.getSolVal(sdsol, betavars[k]) for k in arc_indices)

      dual_slack = model.getSolVal(sdsol, designcostvars[e]) - betavarsum
      assert( isFeasGE(model, dual_slack, 0.0) )

      if probdata.use_big_M: # we have the constraint: M * (1 - auxiliary_variable) >= designcostvars[e] - betavarsum
         auxiliary_variable = vars.KKTdesignvarauxvars[e]

         if model.isFeasZero(dual_slack):
            model.setSolVal(sol, auxiliary_variable, 1)
         else:
            model.setSolVal(sol, auxiliary_variable, 0)

      elif probdata.use_SOS1: # auxvar is primal slack
         auxiliary_variable = vars.KKTdesignvarauxvars[e]
         model.setSolVal(sol, auxiliary_variable, dual_slack)

      else: # no auxiliary variable in this formulation
         pass
   return


def setPrimalObjVal(model: Model, probdata: Probdata, sol, vars: Variables, sdsol, heurvars: Variables) -> None:
   ''' set primal objective variable '''

   costvars = heurvars.costvars
   designcostvars = heurvars.designcostvars
   flowvars = heurvars.flowvars
   designvars = heurvars.designvars

   flow_cost = sum(model.getSolVal(sdsol, flow) * model.getSolVal(sdsol, cost)
                   for flow, cost in zip(flowvars, costvars))
   design_cost = sum(model.getSolVal(sdsol, design) * model.getSolVal(sdsol, designcost)
                     if design is not None else 0.0
                     for design, designcost in zip(designvars, designcostvars))

   model.setSolVal(sol, vars.primalobjval, flow_cost + design_cost)

   return


def setAuxVals(model: Model, probdata: Probdata, sol, vars: Variables, sdsol, heurvars: Variables) -> None:
   ''' set auxiliary variable values from heursol in vars '''

   if probdata.use_valuefunc:
      setPrimalObjVal(model, probdata, sol, vars, sdsol, heurvars)
   else:
      if vars.KKTflowauxvars is None:
         return
      setAuxValsFlowCompl(model, probdata, sol, vars, sdsol, heurvars)
      setAuxValsCapCompl(model, probdata, sol, vars, sdsol, heurvars)
      setAuxValsFlowvarCompl(model, probdata, sol, vars, sdsol, heurvars)
      setAuxValsDesignvarCompl(model, probdata, sol, vars, sdsol, heurvars)

   return


class StrongDualHeur(Heur):
   ''' primal heuristic solving one node of strong duality reformulation and computing KKT solution from SD solution '''

   def __init__(self, probdata: Probdata, vars: Variables, timelimit=1e20, feasfreq=-1) -> None:
      ''' heuristic initialization method, store probdata and variables '''

      super().__init__()
      self.probdata = probdata
      self.vars = vars
      self.timelimit = timelimit
      self.feasfreq = feasfreq

      self.followermodel = Model()

      self.submodel = Model()
      with suppress_print():
         self.heurvars, self.heurconss = createBilevelProblemByStrongDualityReformulation(self.submodel, probdata)
      return


   def heurexec(self, heurtiming, nodeinfeasible) -> dict:
      ''' heuristic execution method, build and and run heuristics on strong-duality formulation
         try to translate solution to KKT solution '''

      result_dict = dict()
      result_dict["result"] = SCIP_RESULT.DIDNOTRUN

      model: Model = self.model
      probdata: Probdata = self.probdata

      # if problem is already feasible, only run at given freq
      if model.getStage() >= SCIP_STAGE.PRESOLVING and model.getNSols() > 0:
         if self.feasfreq < 0 or model.getDepth() % self.feasfreq != 0:
            return result_dict

      result_dict["result"] = SCIP_RESULT.DIDNOTFIND

      costvars = self.vars.costvars
      designcostvars = self.vars.designcostvars
      flowvars = self.vars.flowvars
      designvars = self.vars.designvars
      alphavars = self.vars.alphavars
      betavars = self.vars.betavars
      objective = self.vars.objective

      submodel = self.submodel
      heurvars = self.heurvars
      submodel.freeTransform()

      with suppress_print():

         # copy bounds:
         # possibly move creation of sd-formulation to heurinit and only tighten bounds in exec?
         { submodel.chgVarLb(heurvar, origvar.getLbLocal()) for origvar, heurvar in zip(costvars, heurvars.costvars) }
         { submodel.chgVarUb(heurvar, origvar.getUbLocal()) for origvar, heurvar in zip(costvars, heurvars.costvars) }
         { submodel.chgVarLb(heurvar, origvar.getLbLocal()) for origvar, heurvar in zip(designcostvars, heurvars.designcostvars) if origvar is not None }
         { submodel.chgVarUb(heurvar, origvar.getUbLocal()) for origvar, heurvar in zip(designcostvars, heurvars.designcostvars) if origvar is not None }
         { submodel.chgVarLb(heurvar, origvar.getLbLocal()) for origvar, heurvar in zip(flowvars, heurvars.flowvars) }
         { submodel.chgVarUb(heurvar, origvar.getUbLocal()) for origvar, heurvar in zip(flowvars, heurvars.flowvars) }
         { submodel.chgVarLb(heurvar, origvar.getLbLocal()) for origvar, heurvar in zip(designvars, heurvars.designvars) if origvar is not None }
         { submodel.chgVarUb(heurvar, origvar.getUbLocal()) for origvar, heurvar in zip(designvars, heurvars.designvars) if origvar is not None }
         if not probdata.use_valuefunc:
            { submodel.chgVarLb(heurvar, origvar.getLbLocal()) for origvar, heurvar in zip(alphavars.values(), heurvars.alphavars.values()) }
            { submodel.chgVarUb(heurvar, origvar.getUbLocal()) for origvar, heurvar in zip(alphavars.values(), heurvars.alphavars.values()) }
            { submodel.chgVarLb(heurvar, origvar.getLbLocal()) for origvar, heurvar in zip(betavars, heurvars.betavars) if origvar is not None }
            { submodel.chgVarUb(heurvar, origvar.getUbLocal()) for origvar, heurvar in zip(betavars, heurvars.betavars) if origvar is not None }
            submodel.chgVarLb(heurvars.objective, objective.getLbLocal())
            submodel.chgVarUb(heurvars.objective, objective.getUbLocal())

         # for now, we choose tight feasibilty parameters in nlp heuristic, such that we have a higher chance to be able to just copy the result to KKT form.
         submodel.setParam('numerics/feastol', 1e-9)
         submodel.setParam('numerics/dualfeastol', 1e-9)

         submodel.setIntParam('display/verblevel', 0)
         submodel.hideOutput()

         submodel.setParam('limits/nodes', 1)
         submodel.setParam('lp/solvefreq', -1)
         submodel.setHeuristics(SCIP_PARAMSETTING.AGGRESSIVE)

         submodel.setPresolve(SCIP_PARAMSETTING.FAST)
         submodel.setBoolParam("misc/catchctrlc", False)
         submodel.setBoolParam("misc/allowstrongdualreds", False)

         submodel.setParam("limits/time", self.timelimit)
         try:
            submodel.optimize()
         except Exception:
            return result_dict


      # return if no solution was found
      if submodel.getNSols() == 0:
         return result_dict

      sdsol = submodel.getBestSol()

      # build solution for main model
      sol = model.createOrigSol(heur=self)
      fixedvars = [model.isEQ(var.getLbGlobal(), var.getUbGlobal()) for var in model.getVars()]

      # fixed vars
      { model.setSolVal(sol, var, var.getLbGlobal()) for var, fixed in zip(model.getVars(), fixedvars) if fixed }

      # leader vars
      { model.setSolVal(sol, cvar, submodel.getSolVal(sdsol, heurcvar)) for cvar, heurcvar in zip(costvars, heurvars.costvars)}
      { model.setSolVal(sol, Dcvar, submodel.getSolVal(sdsol, heurDcvar)) for Dcvar, heurDcvar in zip(designcostvars, heurvars.designcostvars) if Dcvar is not None }
      model.setSolVal(sol, objective, submodel.getSolVal(sdsol, heurvars.objective))

      # primal vars
      { model.setSolVal(sol, flvar, submodel.getSolVal(sdsol, heurflvar)) for flvar, heurflvar in zip(flowvars, heurvars.flowvars) }
      { model.setSolVal(sol, Dvar, submodel.getSolVal(sdsol, heurDvar)) for Dvar, heurDvar in zip(designvars, heurvars.designvars) if Dvar is not None }

      if not probdata.use_valuefunc:
         # dual vars
         { model.setSolVal(sol, avar, submodel.getSolVal(sdsol, heuravar)) for avar, heuravar in zip(alphavars.values(), heurvars.alphavars.values()) }
         { model.setSolVal(sol, bvar, submodel.getSolVal(sdsol, heurbvar)) for bvar, heurbvar in zip(betavars, heurvars.betavars) if bvar is not None }

      # auxiliary vars
      setAuxVals(model, probdata, sol, self.vars, sdsol, heurvars)

      stored = model.trySol(sol)

      if stored:
         result_dict["result"] = SCIP_RESULT.FOUNDSOL

      return result_dict


class Follower(Heur):
   ''' primal heuristic searching for feasible solution of follower problem satisfying follower constraint and trying to find
    leader variables satisfying leader constraint and leading to the follower solution being optimal '''

   def __init__(self, probdata: Probdata, vars: Variables, feasfreq: int=1) -> None:
      ''' heuristic initialization method, store probdata and variables '''

      super().__init__()
      self.probdata = probdata
      self.vars = vars
      self.feasfreq = feasfreq

      self.followermodel = Model()
      self.leadermodel = Model()

      with suppress_print():
         # create followermodel
         self.followervars, self.followerconss = createNominalPrimalDualProblem(self.followermodel, probdata) # using nominal costs
         createFollowerConstraint(self.followermodel, probdata, self.followervars, self.followerconss) # add follower constraints

         # create leadermodel
         self.leadervars, self.leaderconss = createBilevelProblemByKKTReformulation(self.leadermodel, probdata) # create bilevel problem

      return

   def isHeurOptimal(self) -> bool:
      ''' checks whether follower/leader space guarantees that followerheur always finds optimal solutions

         this is the case if for every not-fixed leader variable the corresponding follower variable is fixed to zero '''

      model: Model = self.model
      probdata: Probdata = self.probdata

      # first we check some cases where we know that the heur is optimal:
      if probdata.follower_constraint == FollowerConstraint.NO_BOILER and probdata.leader_constraint == LeaderConstraint.ONLY_GAS:
         return True

      if probdata.follower_constraint == FollowerConstraint.NO_BOILER and probdata.leader_constraint == LeaderConstraint.ONLY_DESIGN_BOILER:
         return True

      if probdata.follower_constraint == FollowerConstraint.NO_STORAGE and probdata.leader_constraint == LeaderConstraint.ONLY_DESIGN_STORAGE:
         return True

      if probdata.follower_constraint == FollowerConstraint.NO_HEATPUMP and probdata.leader_constraint == LeaderConstraint.ONLY_DESIGN_HEATPUMP:
         return True

      # due to fixings we might still be in a setting where the heuristic is optimal, check this in the following
      flowvars = self.vars.flowvars
      designvars = self.vars.designvars
      costvars = self.vars.costvars
      designcostvars = self.vars.designcostvars

      for flow, cost in zip(flowvars, costvars):
         if not model.isEQ(cost.getUbLocal(), cost.getLbLocal()) and model.isPositive(flow.getUbLocal()):
            # c is not fixed and flow not fixed to zero -> heur does not guarantee to produce optimal solutions
            return False

      for design, designcost in zip(designvars, designcostvars):
         if design is None:
            continue
         if not model.isEQ(designcost.getUbLocal(), designcost.getLbLocal()) and model.isPositive(design.getUbLocal()):
            # d is not fixed and design not fixed to zero -> heur does not guarantee to produce optimal solutions
            return False

      # none of the above were true
      return True


   def heurexec(self, heurtiming, nodeinfeasible) -> dict:
      ''' heuristic execution method, build and solve follower problem with follower constraint
         try to find leader variables making found solution optimal '''

      result_dict = dict()
      result_dict["result"] = SCIP_RESULT.DIDNOTRUN

      model: Model = self.model
      probdata: Probdata = self.probdata

      # if problem is already feasible, only run at given freq
      if model.getStage() >= SCIP_STAGE.PRESOLVING and model.getNSols() > 0:
         if self.feasfreq < 0 or model.getDepth() % self.feasfreq != 0:
            return result_dict

      result_dict["result"] = SCIP_RESULT.DIDNOTFIND

      costvars = self.vars.costvars
      designcostvars = self.vars.designcostvars
      flowvars = self.vars.flowvars
      designvars = self.vars.designvars
      alphavars = self.vars.alphavars
      betavars = self.vars.betavars
      objective = self.vars.objective

      followermodel = self.followermodel
      followervars = self.followervars
      followermodel.freeTransform()

      # copy bounds:
      { followermodel.chgVarLb(heurvar, origvar.getLbLocal()) for origvar, heurvar in zip(flowvars, followervars.flowvars) }
      { followermodel.chgVarUb(heurvar, origvar.getUbLocal()) for origvar, heurvar in zip(flowvars, followervars.flowvars) }
      { followermodel.chgVarLb(heurvar, origvar.getLbLocal()) for origvar, heurvar in zip(designvars, followervars.designvars) if origvar is not None }
      { followermodel.chgVarUb(heurvar, origvar.getUbLocal()) for origvar, heurvar in zip(designvars, followervars.designvars) if origvar is not None }

      #followermodel.writeProblem(trans=False, filename="follower.cip", verbose=0)
      # copy precision parameters
      followermodel.setParam('numerics/feastol', model.getParam('numerics/feastol'))
      followermodel.setParam('numerics/dualfeastol', model.getParam('numerics/dualfeastol'))

      followermodel.setIntParam('display/verblevel', 0)
      followermodel.hideOutput()

      followermodel.setBoolParam("misc/catchctrlc", False)
      followermodel.setBoolParam("misc/allowstrongdualreds", False)

      try:
         followermodel.optimize()
      except Exception:
         return result_dict

      # return if no solution was found
      if followermodel.getNSols() == 0:
         return result_dict

      followersol = followermodel.getBestSol()

      # we check feasibility of sd solution
      with suppress_print():
         feas_primal: bool = checkSolPrimalConss(model, probdata, followermodel, followersol, followervars)

      if not feas_primal:
         return result_dict

      leadermodel = self.leadermodel
      leadervars = self.leadervars
      leadermodel.freeTransform()

      # copy leader and dual vars bounds
      { leadermodel.chgVarLb(heurvar, origvar.getLbLocal()) for origvar, heurvar in zip(costvars, leadervars.costvars) }
      { leadermodel.chgVarUb(heurvar, origvar.getUbLocal()) for origvar, heurvar in zip(costvars, leadervars.costvars) }
      { leadermodel.chgVarLb(heurvar, origvar.getLbLocal()) for origvar, heurvar in zip(designcostvars, leadervars.designcostvars) if origvar is not None }
      { leadermodel.chgVarUb(heurvar, origvar.getUbLocal()) for origvar, heurvar in zip(designcostvars, leadervars.designcostvars) if origvar is not None }
      if not probdata.use_valuefunc:
         { leadermodel.chgVarLb(heurvar, origvar.getLbLocal()) for origvar, heurvar in zip(alphavars.values(), leadervars.alphavars.values()) }
         { leadermodel.chgVarUb(heurvar, origvar.getUbLocal()) for origvar, heurvar in zip(alphavars.values(), leadervars.alphavars.values()) }
         { leadermodel.chgVarLb(heurvar, origvar.getLbLocal()) for origvar, heurvar in zip(betavars, leadervars.betavars) if origvar is not None }
         { leadermodel.chgVarUb(heurvar, origvar.getUbLocal()) for origvar, heurvar in zip(betavars, leadervars.betavars) if origvar is not None }
         leadermodel.chgVarLb(leadervars.objective, objective.getLbLocal())
         leadermodel.chgVarUb(leadervars.objective, objective.getUbLocal())

      # fix primal vars to follower solution
      { leadermodel.chgVarLb(heurvar,  model.getSolVal(followersol, origvar)) for origvar, heurvar in zip(followervars.flowvars, leadervars.flowvars) }
      { leadermodel.chgVarUb(heurvar, model.getSolVal(followersol, origvar)) for origvar, heurvar in zip(followervars.flowvars, leadervars.flowvars) }
      { leadermodel.chgVarLb(heurvar, model.getSolVal(followersol, origvar)) for origvar, heurvar in zip(followervars.designvars, leadervars.designvars) if origvar is not None }
      { leadermodel.chgVarUb(heurvar, model.getSolVal(followersol, origvar)) for origvar, heurvar in zip(followervars.designvars, leadervars.designvars) if origvar is not None }

      # for now, we choose tight feasibilty parameters, such that we have a higher chance to be able to just copy the result to original problem.
      leadermodel.setParam('numerics/feastol', model.getParam('numerics/feastol'))
      leadermodel.setParam('numerics/dualfeastol', model.getParam('numerics/dualfeastol'))

      leadermodel.setIntParam('display/verblevel', 0)
      leadermodel.hideOutput()

      leadermodel.setBoolParam("misc/catchctrlc", False)
      leadermodel.setBoolParam("misc/allowstrongdualreds", False)

      leadermodel.setParam('constraints/SOS1/sosconsprop', True)
      leadermodel.setParam('constraints/SOS1/maxtightenbds', -1)
      leadermodel.presolve()
      #leadermodel.writeProblem("leader.cip", trans=True, verbose=0)
      try:
         leadermodel.optimize()
      except Exception as e:
         return result_dict

      # return if no solution was found
      if leadermodel.getNSols() == 0:
         return result_dict

      leadersol = leadermodel.getBestSol()

      # build solution for main model
      sol = model.createOrigSol(heur=self)
      fixedvars = [model.isEQ(var.getLbGlobal(), var.getUbGlobal()) for var in model.getVars()]

      # fixed vars
      { model.setSolVal(sol, var, var.getLbGlobal()) for var, fixed in zip(model.getVars(), fixedvars) if fixed }

      # leader vars
      { model.setSolVal(sol, cvar, leadermodel.getSolVal(leadersol, heurcvar)) for cvar, heurcvar in zip(costvars, leadervars.costvars)}
      { model.setSolVal(sol, Dcvar, leadermodel.getSolVal(leadersol, heurDcvar)) for Dcvar, heurDcvar in zip(designcostvars, leadervars.designcostvars) if Dcvar is not None}
      model.setSolVal(sol, objective, leadermodel.getSolVal(leadersol, leadervars.objective))

      # primal vars
      { model.setSolVal(sol, flvar, leadermodel.getSolVal(leadersol, heurflvar)) for flvar, heurflvar in zip(flowvars, leadervars.flowvars) }
      { model.setSolVal(sol, Dvar, leadermodel.getSolVal(leadersol, heurDvar)) for Dvar, heurDvar in zip(designvars, leadervars.designvars) if Dvar is not None }

      if not probdata.use_valuefunc:
         # dual vars
         { model.setSolVal(sol, avar, leadermodel.getSolVal(leadersol, heuravar)) for avar, heuravar in zip(alphavars.values(), leadervars.alphavars.values()) }
         { model.setSolVal(sol, bvar, leadermodel.getSolVal(leadersol, heurbvar)) for bvar, heurbvar in zip(betavars, leadervars.betavars) if bvar is not None }

      # auxiliary vars
      setAuxVals(model, probdata, sol, self.vars, leadersol, leadervars)

      solval = model.getSolObjVal(sol, original=False)
      stored = model.trySol(sol)

      if stored:
         result_dict["result"] = SCIP_RESULT.FOUNDSOL

      if self.isHeurOptimal():
         if model.getStage() > SCIP_STAGE.PRESOLVING:
            model.updateNodeLowerbound(model.getCurrentNode(), solval)
         else:
            model.setObjlimit(solval)
            print("Interrupting solve, Heuristic solution is optimal!\n")
            model.setPresolve(SCIP_PARAMSETTING.OFF)
            model.interruptSolve()


      return result_dict


class LPLeader(Heur):
   ''' primal heuristic setting the leader variables to the current LP values and solving follower problem with various fixed leaders '''

   def __init__(self, probdata: Probdata, vars: Variables, feasfreq: int=1, timelimit: int=-1) -> None:
      ''' heuristic initialization method, store probdata and variables '''

      super().__init__()
      self.probdata = probdata
      self.vars = vars
      self.feasfreq = feasfreq
      self.timelimit = timelimit
      self.ncalls = 0

      self.leadermodel = Model()

      with suppress_print():
         # create leadermodel
         #self.leadervars, self.leaderconss = createBilevelProblemByKKTReformulation(self.leadermodel, probdata) # create bilevel problem
         self.leadervars, self.leaderconss = createBilevelProblemByStrongDualityReformulation(self.leadermodel, probdata)

      return

   def heurexec(self, heurtiming, nodeinfeasible) -> dict:
      ''' heuristic execution method, build and solve follower problem using fixed leader variables '''

      result_dict = dict()
      result_dict["result"] = SCIP_RESULT.DIDNOTRUN

      model: Model = self.model
      probdata: Probdata = self.probdata

      self.ncalls += 1

      # if problem is already feasible, only run at given freq
      if model.getStage() >= SCIP_STAGE.PRESOLVING and model.getNSols() > 0:
         if self.feasfreq < 0 or model.getDepth() % self.feasfreq != 0 or self.ncalls % self.feasfreq != 0:
            return result_dict

      result_dict["result"] = SCIP_RESULT.DIDNOTFIND

      costvars = self.vars.costvars
      designcostvars = self.vars.designcostvars
      flowvars = self.vars.flowvars
      designvars = self.vars.designvars
      alphavars = self.vars.alphavars
      betavars = self.vars.betavars
      objective = self.vars.objective

      # set leader vars to current LP values
      costvals = [ model.getSolVal(None, costvar) for costvar in costvars ]
      designcostvals = [  model.getSolVal(None, designcostvar) if designcostvar is not None else 0.0 for designcostvar in designcostvars ]

      if any([ model.isInfinity(val) for val in costvals + designcostvals ]):
         return result_dict

      # create followermodel
      followermodel = Model()
      with suppress_print():
         followervars, followerconss = createNominalPrimalDualProblem(followermodel, probdata, costs=costvals, designcosts=designcostvals)

      followermodel.freeTransform()

      # copy bounds:
      { followermodel.chgVarLb(heurvar, origvar.getLbLocal()) for origvar, heurvar in zip(flowvars, followervars.flowvars) }
      { followermodel.chgVarUb(heurvar, origvar.getUbLocal()) for origvar, heurvar in zip(flowvars, followervars.flowvars) }
      { followermodel.chgVarLb(heurvar, origvar.getLbLocal()) for origvar, heurvar in zip(designvars, followervars.designvars) if origvar is not None }
      { followermodel.chgVarUb(heurvar, origvar.getUbLocal()) for origvar, heurvar in zip(designvars, followervars.designvars) if origvar is not None }

      # copy precision parameters
      followermodel.setParam('numerics/feastol', model.getParam('numerics/feastol'))
      followermodel.setParam('numerics/dualfeastol', model.getParam('numerics/dualfeastol'))

      followermodel.setIntParam('display/verblevel', 0)
      followermodel.hideOutput()

      followermodel.setBoolParam("misc/catchctrlc", False)
      followermodel.setBoolParam("misc/allowstrongdualreds", False)

      if self.timelimit > 0:
         followermodel.setParam("limits/time", self.timelimit)
      try:
         followermodel.optimize()
      except Exception:
         return result_dict

      # return if no solution was found
      if followermodel.getNSols() == 0:
         return result_dict

      followersol = followermodel.getBestSol()

      # we check feasibility of sd solution
      with suppress_print():
         feas_primal: bool = checkSolPrimalConss(model, probdata, followermodel, followersol, followervars)

      if not feas_primal:
         return result_dict

      leadermodel = self.leadermodel
      leadervars = self.leadervars
      leadermodel.freeTransform()

      # copy leader and dual vars bounds
      { leadermodel.chgVarLb(heurvar, origvar.getLbLocal()) for origvar, heurvar in zip(costvars, leadervars.costvars) }
      { leadermodel.chgVarUb(heurvar, origvar.getUbLocal()) for origvar, heurvar in zip(costvars, leadervars.costvars) }
      { leadermodel.chgVarLb(heurvar, origvar.getLbLocal()) for origvar, heurvar in zip(designcostvars, leadervars.designcostvars) if origvar is not None }
      { leadermodel.chgVarUb(heurvar, origvar.getUbLocal()) for origvar, heurvar in zip(designcostvars, leadervars.designcostvars) if origvar is not None }
      if not probdata.use_valuefunc:
         { leadermodel.chgVarLb(heurvar, origvar.getLbLocal()) for origvar, heurvar in zip(alphavars.values(), leadervars.alphavars.values()) }
         { leadermodel.chgVarUb(heurvar, origvar.getUbLocal()) for origvar, heurvar in zip(alphavars.values(), leadervars.alphavars.values()) }
         { leadermodel.chgVarLb(heurvar, origvar.getLbLocal()) for origvar, heurvar in zip(betavars, leadervars.betavars) if origvar is not None }
         { leadermodel.chgVarUb(heurvar, origvar.getUbLocal()) for origvar, heurvar in zip(betavars, leadervars.betavars) if origvar is not None }
         leadermodel.chgVarLb(leadervars.objective, objective.getLbLocal())
         leadermodel.chgVarUb(leadervars.objective, objective.getUbLocal())

      # fix primal vars to follower solution
      { leadermodel.chgVarLb(heurvar,  model.getSolVal(followersol, origvar)) for origvar, heurvar in zip(followervars.flowvars, leadervars.flowvars) }
      { leadermodel.chgVarUb(heurvar, model.getSolVal(followersol, origvar)) for origvar, heurvar in zip(followervars.flowvars, leadervars.flowvars) }
      { leadermodel.chgVarLb(heurvar, model.getSolVal(followersol, origvar)) for origvar, heurvar in zip(followervars.designvars, leadervars.designvars) if origvar is not None }
      { leadermodel.chgVarUb(heurvar, model.getSolVal(followersol, origvar)) for origvar, heurvar in zip(followervars.designvars, leadervars.designvars) if origvar is not None }

      # for now, we choose tight feasibilty parameters, such that we have a higher chance to be able to just copy the result to original problem.
      leadermodel.setParam('numerics/feastol', model.getParam('numerics/feastol'))
      leadermodel.setParam('numerics/dualfeastol', model.getParam('numerics/dualfeastol'))

      leadermodel.setIntParam('display/verblevel', 0)
      leadermodel.hideOutput()

      leadermodel.setBoolParam("misc/catchctrlc", False)
      leadermodel.setBoolParam("misc/allowstrongdualreds", False)

      leadermodel.setParam('constraints/SOS1/sosconsprop', True)
      leadermodel.setParam('constraints/SOS1/maxtightenbds', -1)
      leadermodel.presolve()
      #leadermodel.writeProblem("leader.cip", trans=True, verbose=0)
      try:
         leadermodel.optimize()
      except Exception as e:
         return result_dict

      # return if no solution was found
      if leadermodel.getNSols() == 0:
         return result_dict

      leadersol = leadermodel.getBestSol()

      # build solution for main model
      sol = model.createOrigSol(heur=self)
      fixedvars = [model.isEQ(var.getLbGlobal(), var.getUbGlobal()) for var in model.getVars()]

      # fixed vars
      { model.setSolVal(sol, var, var.getLbGlobal()) for var, fixed in zip(model.getVars(), fixedvars) if fixed }

      # leader vars
      { model.setSolVal(sol, cvar, leadermodel.getSolVal(leadersol, heurcvar)) for cvar, heurcvar in zip(costvars, leadervars.costvars)}
      { model.setSolVal(sol, Dcvar, leadermodel.getSolVal(leadersol, heurDcvar)) for Dcvar, heurDcvar in zip(designcostvars, leadervars.designcostvars) if Dcvar is not None}
      model.setSolVal(sol, objective, leadermodel.getSolVal(leadersol, leadervars.objective))

      # primal vars
      { model.setSolVal(sol, flvar, leadermodel.getSolVal(leadersol, heurflvar)) for flvar, heurflvar in zip(flowvars, leadervars.flowvars) }
      { model.setSolVal(sol, Dvar, leadermodel.getSolVal(leadersol, heurDvar)) for Dvar, heurDvar in zip(designvars, leadervars.designvars) if Dvar is not None }

      if not probdata.use_valuefunc:
         # dual vars
         { model.setSolVal(sol, avar, leadermodel.getSolVal(leadersol, heuravar)) for avar, heuravar in zip(alphavars.values(), leadervars.alphavars.values()) }
         { model.setSolVal(sol, bvar, leadermodel.getSolVal(leadersol, heurbvar)) for bvar, heurbvar in zip(betavars, leadervars.betavars) if bvar is not None }

      # auxiliary vars
      setAuxVals(model, probdata, sol, self.vars, leadersol, leadervars)

      solval = model.getSolObjVal(sol, original=False)
      stored = model.trySol(sol)

      if stored:
         result_dict["result"] = SCIP_RESULT.FOUNDSOL

      return result_dict
