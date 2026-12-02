"""
This file is part of the program RODES:
Robust Optimization for the Design of Energy Systems

Content: Value function constraint handler

Year: 2025-2026

Author: Jonas Alker
"""

from pyscipopt import Model, Conshdlr, SCIP_RESULT, quicksum
from generate_bilevel import createFollowerConstraint, suppress_print
from probdata import Probdata, Variables, Constraints
from generate_primal import createVarsNominal, createConssNominal, createPrimalObjectiveExpression


class ConshdlrValue(Conshdlr):
   def __init__(self, probdata: Probdata, vars: Variables):
      super().__init__()
      self.probdata = probdata
      self.vars = vars

      self.followermodel = Model()
      self.followervars = Variables()
      self.followerconss = Constraints()
      self.create_follower()
      self.ncuts = 0

   def create_follower(self, addfollowercons=False) -> None:
      ''' builds follower model (creates vars and constraints) '''
      probdata = self.probdata
      followermodel = self.followermodel
      followervars = self.followervars
      followerconss = self.followerconss

      # create nominal problem
      with suppress_print():
         createVarsNominal(followermodel, probdata, followervars, followerconss)
         createConssNominal(followermodel, probdata, followervars, followerconss)
      objective, sense = createPrimalObjectiveExpression(probdata, followervars, costs=probdata.costs, designcosts=probdata.nwdcosts)

      followermodel.setObjective(objective, sense)

      if addfollowercons:
         createFollowerConstraint(followermodel, probdata, followervars, followerconss)

      # some settings:
      followermodel.setBoolParam("misc/catchctrlc", False)
      followermodel.setBoolParam("misc/allowstrongdualreds", False)
      followermodel.setParam("display/verblevel", 0)
      followermodel.hideOutput()

      return

   def solve_follower(self, costs: list, designcosts: list) -> None:
      ''' solves follower model with given objective function '''
      probdata = self.probdata
      followermodel = self.followermodel
      followervars = self.followervars

      # free previous solve
      followermodel.freeTransform()

      objective, sense = createPrimalObjectiveExpression(probdata, followervars, costs=costs, designcosts=designcosts)
      followermodel.setObjective(objective, sense)

      followermodel.optimize()

      return

   def get_follower_objval(self) -> float:
      ''' returns follower model objective value
       followermodel needs to be solved before by calling
       self.solve_follower(costs, designcosts) '''
      followermodel = self.followermodel

      if followermodel.getStatus() == "optimal":
         bestsol = followermodel.getBestSol()
         objval = followermodel.getSolObjVal(bestsol, original=True)
      else:
         print(f"careful! Followermodel not solved to optimality! Status: {followermodel.getStatus()}")
         objval = - followermodel.infinity()

      return objval


   def checkValueCons(self, solution) -> bool:
      ''' checks fesibility of value function constraint '''
      model: Model = self.model
      costvars = self.vars.costvars
      designcostvars = self.vars.designcostvars

      # get current leader variables
      costs = [ model.getSolVal(solution, cost) for cost in costvars ]
      designcosts = [ model.getSolVal(solution, designcost) if designcost is not None else 0.0 for designcost in designcostvars ]
      primal_obj = model.getSolVal(solution, self.vars.primalobjval)

      # solve follower problem with current leader values
      self.solve_follower(costs, designcosts)
      followerval = self.get_follower_objval()

      #print(primal_obj, followerval, "feasible:", model.isFeasLE(primal_obj - followerval, 0.0))
      if model.isFeasLE(primal_obj - followerval, 0.0):
         return True
      else:
         return False


   def addValueConstraint(self) -> None:
      ''' adds linear relaxation of value function constraint
      the primal solution has to be better than the found followersolution (x, D):
      primal_obj <= c^T x + d^T D '''

      model: Model = self.model
      costvars = self.vars.costvars
      designcostvars = self.vars.designcostvars

      followermodel = self.followermodel
      followerflowvars = self.followervars.flowvars
      followerdesignvars = self.followervars.designvars

      assert( followermodel.getStatus() == "optimal" )
      # get follower sol:
      followersol = followermodel.getBestSol()
      followerflow = [ followermodel.getSolVal(followersol, flowvar) for flowvar in followerflowvars ]
      followerdesign = [ followermodel.getSolVal(followersol, designvar) if designvar is not None else 0.0 for designvar in followerdesignvars ]

      primalobjval = self.vars.primalobjval

      flow_cost = quicksum(flow * cost for flow, cost in zip(followerflow, costvars))
      design_cost = quicksum(design * designcost if designcost is not None else 0.0 for design, designcost in zip(followerdesign, designcostvars))

      model.addCons(primalobjval <= flow_cost + design_cost,
                    name=f"value_{self.ncuts}")

      flw = sum(flow * cost.getUbLocal() for flow, cost in zip(followerflow, costvars))

      des = 0
      for design, designcost in zip(followerdesignvars, designcostvars):
         if design is None:
            continue
         if design.name == "D_Electricity_Hot_water":
            boiler_cost = designcost
            boiler = followermodel.getSolVal(followersol, design)
         else:
            des += followermodel.getSolVal(followersol, design) * designcost.getUbLocal()
      # print(f"{primalobjval} <= {flw + des} + {boiler} * {boiler_cost} ")
      # print("added cons")
      self.ncuts += 1

      return

   def consenforelax(self, solution, constraints, nusefulconss, solinfeasible)-> dict:
      '''calls enforcing method of constraint handler for a relaxation solution for all constraints added'''
      result_dict = dict()

      feasible = self.checkValueCons(solution)
      if feasible:
         result_dict["result"] = SCIP_RESULT.FEASIBLE
      else:
         self.addValueConstraint()
         result_dict["result"] = SCIP_RESULT.CONSADDED

      return result_dict

   def consenfops(self, constraints, nusefulconss, solinfeasible, objinfeasible) -> dict:
      '''calls enforcing method of constraint handler for pseudo solution for all constraints added'''
      result_dict = dict()

      feasible = self.checkValueCons(None)
      if feasible:
         result_dict["result"] = SCIP_RESULT.FEASIBLE
      else:
         self.addValueConstraint()
         result_dict["result"] = SCIP_RESULT.CONSADDED

      return result_dict

   def consenfolp(self, constraints, nusefulconss, solinfeasible):
      '''calls enforcing method of constraint handler for LP solution for all constraints added'''
      result_dict = dict()

      feasible = self.checkValueCons(None)
      if feasible:
         result_dict["result"] = SCIP_RESULT.FEASIBLE
      else:
         self.addValueConstraint()
         result_dict["result"] = SCIP_RESULT.CONSADDED

      return result_dict

   def conscheck(self, constraints, solution, checkintegrality, checklprows, printreason, completely) -> SCIP_RESULT:
      '''calls feasibility check method of constraint handler '''
      result_dict = dict()

      feasible = self.checkValueCons(solution)
      if feasible:
         result_dict["result"] = SCIP_RESULT.FEASIBLE
      else:
         result_dict["result"] = SCIP_RESULT.INFEASIBLE

      return result_dict

   def conslock(self, constraint, locktype, nlockspos, nlocksneg) -> None:
      '''variable rounding lock method of constraint handler'''
      model: Model = self.model

      flowvars = self.vars.flowvars
      designvars = self.vars.designvars

      costvars = self.vars.costvars
      designcostvars = self.vars.designcostvars
      try:
         # constraint may become violated by decreasing the value of c if flow is not fixed to zero
         [ model.addVarLocksType(cost, locktype, nlockspos, nlocksneg)
         for flow, cost in zip(flowvars, costvars)
         if model.isPositive(flow.getUbGlobal()) ]

         # constraint may become violated by decreasing the value of d if design is not fixed to zero
         [ model.addVarLocksType(designcost, locktype, nlockspos, nlocksneg)
         for design, designcost in zip(designvars, designcostvars)
         if design is not None and model.isPositive(design.getUbGlobal()) ]
      except ReferenceError:
         pass

   def conspresol(self, constraints, nrounds, presoltiming,
                     nnewfixedvars, nnewaggrvars, nnewchgvartypes, nnewchgbds, nnewholes,
                     nnewdelconss, nnewaddconss, nnewupgdconss, nnewchgcoefs, nnewchgsides, result_dict):
      '''calls presolving method of constraint handler '''
      probdata = self.probdata

      if self.ncuts > 0:
         return result_dict


      # todo fix model creation
      self.followermodel = Model()
      self.followervars = Variables()
      self.followerconss = Constraints()
      with suppress_print():
         self.create_follower(addfollowercons=True)

      # solve follower problem with nominal costs
      self.solve_follower(probdata.costs, probdata.nwdcosts)
      # add initial value constraint
      self.addValueConstraint()

      result_dict["naddconss"] += 1


      self.followermodel = Model()
      self.followervars = Variables()
      self.followerconss = Constraints()
      with suppress_print():
         self.create_follower(addfollowercons=False)

      # solve follower problem with nominal costs
      self.solve_follower(probdata.costs, probdata.nwdcosts)
      # add initial value constraint
      self.addValueConstraint()

      result_dict["naddconss"] += 1

      return result_dict

   def conssepalp(self, constraints, nusefulconss) -> dict:
      '''calls separator method of constraint handler to separate LP solution '''
      result_dict = dict()

      feasible = self.checkValueCons(None)
      if feasible:
         result_dict["result"] = SCIP_RESULT.DIDNOTFIND
      else:
         self.addValueConstraint()
         result_dict["result"] = SCIP_RESULT.CONSADDED

      return result_dict

   def conssepasol(self, constraints, nusefulconss, solution) -> dict:
      '''calls separator method of constraint handler to separate given primal solution '''
      result_dict = dict()

      feasible = self.checkValueCons(None)
      if feasible:
         result_dict["result"] = SCIP_RESULT.DIDNOTFIND
      else:
         self.addValueConstraint()
         result_dict["result"] = SCIP_RESULT.CONSADDED

      return result_dict

   def consinitpre(self, constraints: quicksum) -> None:
      ''' called when solving process is about to begin, we copy solving parameters here '''
      model = self.model
      followermodel = self.followermodel

      print("copied params")
      followermodel.setParam("numerics/feastol", model.getParam("numerics/feastol"))
      followermodel.setParam("numerics/dualfeastol", model.getParam("numerics/dualfeastol"))
      followermodel.setParam("numerics/epsilon", model.getParam("numerics/epsilon"))

      return