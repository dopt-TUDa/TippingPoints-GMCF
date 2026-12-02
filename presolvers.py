"""
This file is part of the program RODES:
Robust Optimization for the Design of Energy Systems

Content: Presolvers for TP
- Flowprop - propagates flow values via graph - dominated by linear constraint propagation
- Designprop - solves follower problem with leader bounds and propagates follower variables based on follower opt. value
- DesignMinpresol - propagates upper bounds from flows to design variables - dominated by dualfix
- Alphapresol - propagates alpha bounds on adjacent nodes - dominated by linear constraint propagation
- Betapresol - propagates beta bounds based on design bound - dominated by linear constraint propagation
- Leaderprop - propagates leader bounds based on primalbound
- SDLinear - creates strong duality constraint
- Dualconscard - creates cardinality or SOS1 constraint based on vertex degrees - a node with outgoing flow needs to have incoming flow and vice versa
- CycleCard - creates cardinality constraint for cycles
- OBBT - custom OBBT version
- MaxeffPresol - computes flow upper bounds based on product of efficiencies

Year: 2025-2026

Author: Jonas Alker
"""

from math import exp, log, prod

from pyscipopt import Model, Presol, SCIP_RESULT, Prop
from graph import LARGE_SUPPLY
from probdata import Probdata, Variables, Constraints
from generate_dual import createDualConstraints, createDualObjectiveExpression, createDualVariables
from generate_bilevel import createFollowerConstraint, suppress_print
from generate_primal import computePrimalObjUb, createPrimalObjectiveExpression, createVarsNominal, createConssNominal

class Flowprop(Prop):
   ''' propagator for flow variables, based on node demands and network structure '''

   def __init__(self, probdata: Probdata, vars: Variables) -> None:
      ''' propagator initialization method, store probdata and variables '''

      super().__init__()
      self.probdata = probdata
      self.vars = vars
      self.bestobj = 1e20 # best obj propagator has been called with

   def propflows(self) -> float:
      ''' propagator execution method, propagate linear flow conservation constraints through network '''

      model: Model = self.model
      probdata: Probdata = self.probdata
      flowvars = self.vars.flowvars

      lbs = [var.getLbGlobal() for var in flowvars]
      ubs = [var.getUbGlobal() for var in flowvars]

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

               if maxoutflow[v] < LARGE_SUPPLY:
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
         print(f"Warning: flowpresol did not converge within {probdata.m} iterations")

      nnewubs = sum( tightened for _, tightened in
                    [ model.tightenVarUb(var, newub)
                     for var, newub in zip(flowvars, ubs)
                     if model.getTransformedVar(var).getStatus() != "MULTAGGR" ] )
      nnewlbs = sum( tightened for _, tightened in
                    [ model.tightenVarLb(var, newlb)
                     for var, newlb in zip(flowvars, lbs)
                     if model.getTransformedVar(var).getStatus() != "MULTAGGR" ] )

      return nnewlbs + nnewubs


   def propexec(self, proptiming) -> dict:
      ''' execution method in branch and bound '''

      result_dict = dict()
      result_dict["result"] = SCIP_RESULT.DIDNOTRUN
      model = self.model

      objval = model.getPrimalbound()

      if model.isInfinity(objval) or model.isGE(objval, self.bestobj):
         return result_dict

      self.bestobj = objval
      result_dict["result"] = SCIP_RESULT.DIDNOTFIND

      # propagation routine
      nnewbds = self.propflows()

      result_dict["nchgbds"] = nnewbds
      if nnewbds > 0:
         result_dict["result"] = SCIP_RESULT.REDUCEDDOM

      return result_dict


   def proppresol(self, nrounds, presoltiming, nnewfixedvars, nnewaggrvars, nnewchgvartypes, nnewchgbds, nnewholes,
                  nnewdelconss, nnewaddconss, nnewupgdconss, nnewchgcoefs, nnewchgsides, result_dict: dict) -> dict:
      ''' execution method in presolving stage'''

      model = self.model
      result_dict["result"] = SCIP_RESULT.DIDNOTRUN

      objval = model.getPrimalbound()

      self.bestobj = objval
      result_dict["result"] = SCIP_RESULT.DIDNOTFIND

      # propagation routine
      nnewbds = self.propflows()

      result_dict["nchgbds"] += nnewbds
      if nnewbds > 0:
         result_dict["result"] = SCIP_RESULT.SUCCESS
      return result_dict


class Designprop(Prop):
   ''' propagator for design variables, based on primal feasible solution '''

   def __init__(self, probdata: Probdata, vars: Variables) -> None:
      ''' presolver initialization method, store probdata and variables '''

      super().__init__()
      self.probdata = probdata
      self.vars = vars
      self.bestobj = 1e20 # best obj propagator has been called with

   def propdesignvars(self) -> int:
      ''' propagation method, compute primal bound for upper bounds on leader variables,
         optimal solution with correct leader vars cannot be worse than computed solution  '''

      model: Model = self.model
      probdata: Probdata = self.probdata
      flowvars = self.vars.flowvars
      designvars = self.vars.designvars
      costvars = self.vars.costvars
      designcostvars = self.vars.designcostvars
      alphavars = self.vars.alphavars

      costlbs = [var.getLbGlobal() for var in costvars]
      costubs = [var.getUbGlobal() for var in costvars]
      designcostlbs = [var.getLbGlobal() if var is not None else 0.0 for var in designcostvars]
      designcostubs = [var.getUbGlobal() if var is not None else 0.0 for var in designcostvars]
      flowlbs = [var.getLbGlobal() for var in flowvars]
      flowubs = [var.getUbGlobal() for var in flowvars]
      designlbs = [var.getLbGlobal() if var is not None else 0.0 for var in designvars]
      designubs = [var.getUbGlobal() if var is not None else 0.0 for var in designvars]
      if not probdata.use_valuefunc:
         alphalbs = [var.getLbGlobal() for var in alphavars.values()]
         alphaubs = [var.getUbGlobal() for var in alphavars.values()]

      # do not run for infinite obj
      if any(model.isInfinity(val) for val in costubs + designcostubs):
         return 0

      sum_primallbs = sum(c*x for c, x in zip(costlbs, flowlbs)) + sum(c*x for c, x in zip(designcostlbs, designlbs))
      sum_primalubs = sum(c*x for c, x in zip(costubs, flowubs)) + sum(c*x for c, x in zip(designcostubs, designubs))

      if not probdata.use_valuefunc:
         dual_lb = - sum(alpha*supply for alpha, supply in zip(alphaubs, probdata.supplies) if model.isGT(supply, 0.0)) \
            - sum(alpha*supply for alpha, supply in zip(alphalbs, probdata.supplies) if model.isLT(supply, 0.0))
         dual_ub = - sum(alpha*supply for alpha, supply in zip(alphalbs, probdata.supplies) if model.isGT(supply, 0.0)) \
            - sum(alpha*supply for alpha, supply in zip(alphaubs, probdata.supplies) if model.isLT(supply, 0.0))

      with suppress_print():
         primal_lb = computePrimalObjUb(probdata, costlbs, designcostlbs)
         primal_ub = computePrimalObjUb(probdata, costubs, designcostubs)

         if model.isInfinity(primal_lb) or model.isInfinity(primal_ub):
            return 0

      nnewbounds = 0
      # tighten flow variables
      nnewbounds += sum( tightened for _, tightened in
                        [ model.tightenVarLb(flow, (primal_lb - sum_primalubs + costub * flowub) / costub)
                         for flow, flowub, costub in zip(flowvars, flowubs, costubs)
                         if costub > 0 and not model.isInfinity(costub) and model.getTransformedVar(flow).getStatus() != "MULTAGGR" ] )
      nnewbounds += sum( tightened for _, tightened in
                        [ model.tightenVarUb(flow, (primal_ub - sum_primallbs + costlb * flowlb) / costlb)
                         for flow, flowlb, costlb in zip(flowvars, flowlbs, costlbs)
                         if costlb > 0 and model.getTransformedVar(flow).getStatus() != "MULTAGGR" ] )

      # tighten design variables
      nnewbounds += sum( tightened for _, tightened in
                        [ model.tightenVarUb(design, (primal_ub - sum_primallbs + designcostlb * designlb) / designcostlb)
                         for design, designlb, designcostlb in zip(designvars, designlbs, designcostlbs)
                         if design is not None and designcostlb > 0 and model.getTransformedVar(design).getStatus() != "MULTAGGR" ] )
      nnewbounds += sum( tightened for _, tightened in
                        [ model.tightenVarLb(design, (primal_lb - sum_primalubs + designcostub * designub) / designcostub)
                         for design, designub, designcostub in zip(designvars, designubs, designcostubs)
                         if design is not None and designcostub > 0 and not model.isInfinity(designcostub) and model.getTransformedVar(design).getStatus() != "MULTAGGR" ] )

      if not probdata.use_valuefunc:
         # tighten alpha variables based on follower upper bound
         nnewbounds += sum( tightened for _, tightened in
                           [ model.tightenVarLb(alphavars[node], - (primal_ub - dual_lb + supply * alphaub) / supply)
                           for node, supply, alphaub in zip(probdata.nodes, probdata.supplies, alphaubs)
                           if model.isGT(supply, 0) and not model.isInfinity(alphaub) and model.getTransformedVar(alphavars[node]).getStatus() != "MULTAGGR" ] )
         nnewbounds += sum( tightened for _, tightened in
                           [ model.tightenVarUb(alphavars[node], - (primal_ub - dual_lb + supply * alphalb) / supply)
                           for node, supply, alphalb in zip(probdata.nodes, probdata.supplies, alphalbs)
                           if model.isLT(supply, 0) and not model.isInfinity(- alphalb) and model.getTransformedVar(alphavars[node]).getStatus() != "MULTAGGR" ] )

         # tighten alpha variables based on follower lower bound
         nnewbounds += sum( tightened for _, tightened in
                           [ model.tightenVarUb(alphavars[node], - (primal_lb - dual_ub + supply * alphalb) / supply)
                           for node, supply, alphalb in zip(probdata.nodes, probdata.supplies, alphalbs)
                           if model.isGT(supply, 0) and not model.isInfinity(- alphalb) and model.getTransformedVar(alphavars[node]).getStatus() != "MULTAGGR" ] )
         nnewbounds += sum( tightened for _, tightened in
                           [ model.tightenVarLb(alphavars[node], - (primal_lb - dual_ub + supply * alphaub) / supply)
                           for node, supply, alphaub in zip(probdata.nodes, probdata.supplies, alphaubs)
                           if model.isLT(supply, 0) and not model.isInfinity(alphaub) and model.getTransformedVar(alphavars[node]).getStatus() != "MULTAGGR" ] )

      # tighten designcost variables
      nnewbounds += sum( tightened for _, tightened in
                        [ model.tightenVarLb(designcost, (primal_lb - sum_primalubs + designcostub * designub) / designub)
                         for designcost, designub, designcostub in zip(designcostvars, designubs, designcostubs)
                         if designcost is not None and designub > 0 and not model.isInfinity(designub) and model.getTransformedVar(designcost).getStatus() != "MULTAGGR" ] )
      nnewbounds += sum( tightened for _, tightened in
                        [ model.tightenVarUb(designcost, (primal_ub - sum_primallbs + designcostlb * designlb) / designlb)
                         for designcost, designlb, designcostlb in zip(designcostvars, designlbs, designcostlbs)
                         if designcost is not None and designlb > 0 and model.getTransformedVar(designcost).getStatus() != "MULTAGGR" ] )

      # tighten cost variables
      nnewbounds += sum( tightened for _, tightened in
                        [ model.tightenVarLb(cost, (primal_lb - sum_primalubs + costub * flowub) / flowub)
                         for cost, flowub, costub in zip(costvars, flowubs, costubs)
                         if flowub > 0 and not model.isInfinity(flowub) and model.getTransformedVar(cost).getStatus() != "MULTAGGR" ] )
      nnewbounds += sum( tightened for _, tightened in
                        [ model.tightenVarUb(cost, (primal_ub - sum_primallbs + costlb * flowlb) / flowlb)
                         for cost, flowlb, costlb in zip(flowvars, flowlbs, costlbs)
                         if flowlb > 0 and model.getTransformedVar(cost).getStatus() != "MULTAGGR" ] )

      return nnewbounds


   def propexec(self, proptiming) -> dict:
      ''' execution method in branch and bound '''

      result_dict = dict()
      result_dict["result"] = SCIP_RESULT.DIDNOTRUN
      model = self.model

      objval = model.getPrimalbound()

      if model.isInfinity(objval) or model.isGE(objval, self.bestobj):
         return result_dict

      self.bestobj = objval
      result_dict["result"] = SCIP_RESULT.DIDNOTFIND

      # propagation routine
      nnewubs = self.propdesignvars()

      result_dict["nchgbds"] = nnewubs
      if nnewubs > 0:
         result_dict["result"] = SCIP_RESULT.REDUCEDDOM

      return result_dict


   def proppresol(self, nrounds, presoltiming, nnewfixedvars, nnewaggrvars, nnewchgvartypes, nnewchgbds, nnewholes,
                  nnewdelconss, nnewaddconss, nnewupgdconss, nnewchgcoefs, nnewchgsides, result_dict: dict) -> dict:
      ''' execution method in presolving stage'''

      model = self.model
      result_dict["result"] = SCIP_RESULT.DIDNOTRUN

      objval = model.getPrimalbound()

      self.bestobj = objval
      result_dict["result"] = SCIP_RESULT.DIDNOTFIND

      # propagation routine
      nnewubs = self.propdesignvars()

      result_dict["nchgbds"] += nnewubs
      if nnewubs > 0:
         result_dict["result"] = SCIP_RESULT.SUCCESS
      return result_dict


class DesignMinpresol(Presol):
   ''' presolver for design variables, minimizing design variables to avoid fixings to +inf if d_e == 0 '''

   def __init__(self, probdata: Probdata, vars: Variables) -> None:
      ''' presolver initialization method, store probdata and variables '''

      super().__init__()
      self.probdata = probdata
      self.vars = vars

   def presolexec(self, nrounds, presoltiming) -> dict:
      ''' presolver execution method, set upper bound of design variable to maximal upper bound of corresponding flow variables '''

      result_dict = dict()
      result_dict["result"] = SCIP_RESULT.DIDNOTFIND

      model: Model = self.model
      probdata: Probdata = self.probdata
      flowvars = self.vars.flowvars
      designvars = self.vars.designvars

      maxflow = len(designvars) * [0]

      for flowvar, index in zip(flowvars, probdata.edgeindex):
         maxflow[index] = max(maxflow[index], flowvar.getUbGlobal())

      nnewubs = sum( tightened for _, tightened in
                    [ model.tightenVarUb(var, ub)
                     for var, ub in zip(designvars, maxflow)
                     if var is not None and model.getTransformedVar(var).getStatus() != "MULTAGGR" ] )

      result_dict["nnewchgbds"] = nnewubs
      if nnewubs > 0:
         result_dict["result"] = SCIP_RESULT.SUCCESS

      return result_dict



class Alphapresol(Presol):
   ''' presolver for alpha variables, linear propagation based on complementarity and degree '''

   def __init__(self, probdata: Probdata, vars: Variables) -> None:
      ''' presolver initialization method, store probdata and variables '''

      super().__init__()
      self.probdata = probdata
      self.vars = vars

   def presolexec(self, nrounds, presoltiming) -> dict:
      ''' presolver execution method, propagate linear dual arc constraints through network,
         we also use complementarity and vertex degrees to obtain stronger bounds '''

      result_dict = dict()
      result_dict["result"] = SCIP_RESULT.DIDNOTFIND

      model: Model = self.model
      probdata: Probdata = self.probdata
      flowvars = self.vars.flowvars
      alphavars = self.vars.alphavars
      betavars = self.vars.betavars
      costvars = self.vars.costvars

      nodeindex = {v: i for i, v in enumerate(probdata.nodes)}

      alpha_lb = [alphavars[v].getLbGlobal() for v in probdata.nodes]
      alpha_ub = [alphavars[v].getUbGlobal() for v in probdata.nodes]
      beta_lb = [b.getLbGlobal() if b is not None else 0.0 for b in betavars]
      beta_ub = [b.getUbGlobal() if b is not None else 0.0 for b in betavars]
      cost_lb = [c.getLbGlobal() for c in costvars]
      cost_ub = [c.getUbGlobal() for c in costvars]
      flow_lb = [f.getLbGlobal() for f in flowvars]

      updated = True
      for iter in range(probdata.m): # how often?

         # break if no progress was made in the previous iteration
         if not updated:
            break
         updated = False

         for k, (source, target, eff) in enumerate(zip(probdata.sources, probdata.targets, probdata.effs)):

            s = nodeindex[source]
            t = nodeindex[target]

            if model.isInfinity(beta_ub[k]) or model.isInfinity(cost_ub[k]):
               continue

            # always applicable bound tightening
            if not model.isInfinity(alpha_lb[t]):
                  new_lb = eff * alpha_lb[t] - beta_ub[k] - cost_ub[k]
                  if model.isGT(new_lb, alpha_lb[s]):
                     alpha_lb[s] = new_lb
                     updated = True

            if not model.isInfinity(alpha_ub[s]):
                  new_ub = (alpha_ub[s] + beta_ub[k] + cost_ub[k]) / eff
                  if model.isLT(new_ub, alpha_ub[t]):
                     alpha_ub[t] = new_ub
                     updated = True

            # bound tightening for positive flow variables
            if model.isGT(flow_lb[k], 0.0):
               if not model.isInfinity(alpha_ub[t]):
                  new_ub = eff * alpha_ub[t] - beta_lb[k] - cost_lb[k]
                  if model.isLT(new_ub, alpha_ub[s]):
                     alpha_ub[s] = new_ub
                     updated = True

               if not model.isInfinity(-alpha_lb[s]):
                  new_lb = (alpha_lb[s] + beta_lb[k] + cost_lb[k]) / eff
                  if model.isGT(new_lb, alpha_lb[t]):
                     alpha_lb[t] = new_lb
                     updated = True

            # bound tightening for special case of positive suply and outdegree = 1
            outdegree = probdata.sources.count(source)
            indegree = probdata.targets.count(source)
            supply = probdata.supplies[s]
            if model.isGT(supply, 0.0) and outdegree == 1 and indegree == 0:
               if not model.isInfinity(alpha_ub[t]):
                  new_ub = eff * alpha_ub[t] - beta_lb[k] - cost_lb[k]
                  if model.isLT(new_ub, alpha_ub[s]):
                     alpha_ub[s] = new_ub
                     updated = True

      nnewlbs = sum( tightened for _, tightened in
                    [ model.tightenVarLb(var, lb)
                     for var, lb in zip(alphavars.values(), alpha_lb)
                     if model.getTransformedVar(var).getStatus() != "MULTAGGR" ] )
      nnewubs = sum( tightened for _, tightened in
                    [ model.tightenVarUb(var, ub)
                     for var, ub in zip(alphavars.values(), alpha_ub)
                     if model.getTransformedVar(var).getStatus() != "MULTAGGR"] )

      result_dict["nnewchgbds"] = nnewlbs + nnewubs
      if nnewlbs + nnewubs > 0:
         result_dict["result"] = SCIP_RESULT.SUCCESS

      return result_dict


class Betapresol(Presol):

   def __init__(self, probdata: Probdata, vars: Variables) -> None:
      ''' presolver initialization method, store probdata and variables '''

      super().__init__()
      self.probdata = probdata
      self.vars = vars

   def presolexec(self, nrounds, presoltiming) -> dict:
      ''' presolver execution method, propagate linear constraints '''

      result_dict = dict()
      result_dict["result"] = SCIP_RESULT.DIDNOTFIND

      model: Model = self.model
      probdata: Probdata = self.probdata
      betavars = self.vars.betavars
      designcostvars = self.vars.designcostvars

      nnewubs = sum( tightened for _, tightened in
                    [ model.tightenVarUb(betavar, designcostvars[index].getUbGlobal())
                     for betavar, index in zip(betavars, probdata.edgeindex)
                     if betavar is not None and model.getTransformedVar(betavar).getStatus() != "MULTAGGR" ] )

      result_dict["nnewchgbds"] = nnewubs
      if nnewubs > 0:
         result_dict["result"] = SCIP_RESULT.SUCCESS

      return result_dict



class Leaderprop(Prop):
   ''' propagator for leader variables, based on primal bound '''

   def __init__(self, probdata: Probdata, vars: Variables) -> None:
      ''' propagator initialization method, store probdata and variables '''

      super().__init__()
      self.probdata = probdata
      self.vars = vars

   def propleadervars(self, primalbound: float) -> dict:
      ''' tighten leader variable bounds based on current primalbound '''

      result_dict = dict()
      result_dict["result"] = SCIP_RESULT.DIDNOTFIND

      model: Model = self.model
      probdata: Probdata = self.probdata
      costvars = self.vars.costvars
      designcostvars = self.vars.designcostvars

      model.setObjlimit(primalbound)

      nnewcostlbs = sum( tightened for _, tightened in
                    [ model.tightenVarLbGlobal(var, cost - primalbound)
                     for var, cost in zip(costvars, probdata.costs)
                     if model.getTransformedVar(var).getStatus() != "MULTAGGR" ] )
      nnewcostubs = sum( tightened for _, tightened in
                    [ model.tightenVarUbGlobal(var, cost + primalbound)
                     for var, cost in zip(costvars, probdata.costs)
                     if model.getTransformedVar(var).getStatus() != "MULTAGGR" ] )
      nnewDcostlbs = sum( tightened for _, tightened in
                    [ model.tightenVarLbGlobal(var, cost - primalbound)
                     for var, cost in zip(designcostvars, probdata.nwdcosts)
                     if var is not None and model.getTransformedVar(var).getStatus() != "MULTAGGR" ] )
      nnewDcostubs = sum( tightened for _, tightened in
                    [ model.tightenVarUbGlobal(var, cost + primalbound)
                     for var, cost in zip(designcostvars, probdata.nwdcosts)
                     if var is not None and model.getTransformedVar(var).getStatus() != "MULTAGGR" ] )

      return nnewcostlbs + nnewcostubs + nnewDcostlbs + nnewDcostubs

   def propexec(self, proptiming) -> dict:
      ''' execution method in branch and bound '''

      result_dict = dict()
      result_dict["result"] = SCIP_RESULT.DIDNOTRUN
      model = self.model

      objval = model.getPrimalbound()

      if model.isInfinity(objval) or model.isGE(objval, self.bestobj):
         return result_dict

      self.bestobj = objval
      result_dict["result"] = SCIP_RESULT.DIDNOTFIND

      # propagation routine
      nnewbds = self.propleadervars(objval)

      result_dict["nchgbds"] = nnewbds
      if nnewbds > 0:
         result_dict["result"] = SCIP_RESULT.REDUCEDDOM

      return result_dict


   def proppresol(self, nrounds, presoltiming, nnewfixedvars, nnewaggrvars, nnewchgvartypes, nnewchgbds, nnewholes,
                  nnewdelconss, nnewaddconss, nnewupgdconss, nnewchgcoefs, nnewchgsides, result_dict: dict) -> dict:
      ''' execution method in presolving stage'''

      model = self.model
      result_dict["result"] = SCIP_RESULT.DIDNOTRUN

      objval = model.getPrimalbound()

      self.bestobj = objval
      result_dict["result"] = SCIP_RESULT.DIDNOTFIND

      # propagation routine
      nnewbds = self.propleadervars(objval)

      result_dict["nchgbds"] += nnewbds
      if nnewbds > 0:
         result_dict["result"] = SCIP_RESULT.SUCCESS
      return result_dict


class SDLinear(Presol):
   ''' presolver adding linearization of strong duality constraint '''

   def __init__(self, probdata: Probdata, vars: Variables) -> None:
      ''' presolver initialization method, store probdata and variables '''

      super().__init__()
      self.probdata = probdata
      self.vars = vars
      self.bestobj = 1e20 # best obj propagator has been called with

   def presolexec(self, nrounds, presoltiming) -> dict:
      ''' presolver execution method, add relaxation of strong duality constraint as linear constraint '''

      result_dict = dict()
      result_dict["result"] = SCIP_RESULT.DIDNOTRUN

      model: Model = self.model
      probdata: Probdata = self.probdata
      vars: Variables = self.vars

      objval = model.getPrimalbound()

      if model.isInfinity(objval) or model.isGE(objval, self.bestobj):
         return result_dict

      self.bestobj = objval
      result_dict["result"] = SCIP_RESULT.DIDNOTFIND

      costlbs = [var.getLbGlobal() for var in vars.costvars]
      costubs = [var.getUbGlobal() for var in self.vars.costvars]
      designcostlbs = [var.getLbGlobal() if var is not None else 0.0 for var in vars.designcostvars]
      designcostubs = [var.getUbGlobal() if var is not None else 0.0 for var in self.vars.designcostvars]

      with suppress_print():
         primal_lb = computePrimalObjUb(probdata, costlbs, designcostlbs)
         primal_ub = computePrimalObjUb(probdata, costubs, designcostubs)

      primal_obj, _ = createPrimalObjectiveExpression(probdata, vars, costlbs, designcostlbs)
      dual_obj, _ = createDualObjectiveExpression(model, probdata, vars)

      #model.addCons(primal_obj <= dual_obj, name="sd_linear")
      model.addCons(primal_lb <= dual_obj, name="dual_obj_lb")
      model.addCons(dual_obj <= primal_ub, name="dual_obj_ub")

      result_dict["nnewaddconss"] = 2
      result_dict["result"] = SCIP_RESULT.SUCCESS

      return result_dict


class DualconsCard(Presol):
   ''' presolver adding SOS1/cardinality constraint for dual constraints over arcs with positive flow '''

   def __init__(self, probdata: Probdata, vars: Variables) -> None:
      ''' presolver initialization method, store probdata and variables '''

      super().__init__()
      self.probdata = probdata
      self.vars = vars
      self.consadded = [False] * probdata.m

   def presolexec(self, nrounds, presoltiming) -> dict:
      ''' presolver execution method, add sos1 constraint for dual of flow variable, if one of two flowvars is known to be positive '''

      result_dict = dict()
      result_dict["result"] = SCIP_RESULT.DIDNOTRUN

      model: Model = self.model
      probdata: Probdata = self.probdata
      vars: Variables = self.vars

      if not (probdata.use_big_M or probdata.use_SOS1):
         return result_dict

      result_dict["result"] = SCIP_RESULT.DIDNOTFIND

      flowlbs = [var.getLbGlobal() for var in vars.flowvars]
      flowubs = [var.getUbGlobal() for var in vars.flowvars]

      nconsadded = 0

      for arc, (flowlb, flowub) in enumerate(zip(flowlbs, flowubs)):
         if self.consadded[arc]:
            continue

         if model.isEQ(flowlb, 0.0):
            continue

         assert( flowlb > 0 and not self.consadded[arc])

         src = probdata.sources[arc]
         trgt = probdata.targets[arc]

         for k, node in enumerate(probdata.nodes):
            if node == src:
               srcindex = k
            if node == trgt:
               trgtindex = k

         # add sos1 constraint for incoming arcs at src
         supply = probdata.supplies[srcindex]

         if model.isGT(flowlb, supply):
            # src must have incoming flow

            auxvars = [var for k, (target, var) in enumerate(zip(probdata.targets, vars.KKTflowvarauxvars)) if target == src]
            indegree = probdata.targets.count(src)
            if indegree == 2:
               model.addConsSOS1(auxvars, name=f"mininflow{arc}")
               nconsadded += 1
            elif indegree > 2:
               model.addConsCardinality(auxvars, indegree, name=f"mininflow{arc}")
               nconsadded += 1
            self.consadded[arc] = True


         # add sos1 constraint for outgoing arcs at trgt
         supply = probdata.supplies[trgtindex]

         if model.isGT(flowlb, - supply):
            # trgt must have outgoing flow

            auxvars = [var for k, (source, var) in enumerate(zip(probdata.sources, vars.KKTflowvarauxvars)) if source == trgt]
            outdegree = probdata.sources.count(trgt)
            if outdegree == 2:
               model.addConsSOS1(auxvars, name=f"minoutflow{arc}")
               nconsadded += 1
            elif outdegree > 2:
               model.addConsCardinality(auxvars, outdegree, name=f"mininflow{arc}")
               nconsadded += 1
            self.consadded[arc] = True

      result_dict["nnewaddconss"] = nconsadded
      result_dict["result"] = SCIP_RESULT.SUCCESS

      return result_dict


from collections import defaultdict
def find_cycle_containing_arc(sources, targets, start_arc):
   """
   Find one directed cycle containing the given arc using an iterative DFS
   to prevent RecursionErrors on large graphs.
   """
   n_arcs = len(sources)

   # build adjacency list: node -> [(neighbor, arc_index)]
   adj = defaultdict(list)
   for a in range(n_arcs):
      adj[sources[a]].append((targets[a], a))

   u = sources[start_arc]
   v = targets[start_arc]

   # If the arc points to itself, we found a trivial cycle immediately
   if u == v:
      return [start_arc]

   # Explicit stack for iterative DFS: stores (current_node)
   stack = [v]
   visited = {v}
   parent_arc = {}
   parent_node = {}
   found = False

   while stack:
      node = stack.pop()

      if node == u:
         found = True
         break

      for nxt, arc_idx in adj[node]:
         if nxt not in visited:
            visited.add(nxt)
            parent_arc[nxt] = arc_idx
            parent_node[nxt] = node
            stack.append(nxt)

   if not found:
      return None

   # reconstruct path from u back to v
   path_arcs = []
   cur = u

   while cur != v:
      arc_idx = parent_arc[cur]
      path_arcs.append(arc_idx)
      cur = parent_node[cur]

   path_arcs.reverse()

   # cycle = start_arc + path from v to u
   return [start_arc] + path_arcs
class CycleCard(Presol):
   ''' presolver adding SOS1/cardinality constraint for cycles in network if costs are postive '''


   from collections import defaultdict

   def __init__(self, probdata: Probdata, vars: Variables) -> None:
      ''' presolver initialization method, store probdata and variables '''

      super().__init__()
      self.probdata = probdata
      self.vars = vars


   def presolexec(self, nrounds, presoltiming) -> dict:
      ''' presolver execution method, add cardinality constraint for arc flows in cycle, if one of two flowcosts is known to be positive '''

      result_dict = dict()
      result_dict["result"] = SCIP_RESULT.DIDNOTRUN

      model: Model = self.model
      probdata: Probdata = self.probdata
      vars: Variables = self.vars

      # if not (probdata.use_big_M or probdata.use_SOS1):
      #    return result_dict

      result_dict["result"] = SCIP_RESULT.DIDNOTFIND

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

      result_dict["nnewaddconss"] = nconsadded
      if nconsadded > 0:
         result_dict["result"] = SCIP_RESULT.SUCCESS

      return result_dict

class OBBT(Presol):
   ''' presolver applying OBBT with SOS1 constraints '''

   def __init__(self, probdata: Probdata, vars: Variables) -> None:
      ''' presolver initialization method, store probdata and variables '''

      super().__init__()
      self.probdata = probdata
      self.vars = vars

   def presolinitpre(self) -> None:
      ''' called when presolving is about to begin, use to initialize primal and dual problem '''

      probdata = self.probdata
      costlbs = [var.getLbGlobal() for var in self.vars.costvars]
      costubs = [var.getUbGlobal() for var in self.vars.costvars]
      designcostlbs = [var.getLbGlobal() if var is not None else 0.0 for var in self.vars.designcostvars]
      designcostubs = [var.getUbGlobal() if var is not None else 0.0 for var in self.vars.designcostvars]

      # primal problem
      self.primalmodel = Model()
      self.primalvars = Variables()
      self.primalconss = Constraints()

      with suppress_print():
         createVarsNominal(self.primalmodel, probdata, self.primalvars, self.primalconss)
         createConssNominal(self.primalmodel, probdata, self.primalvars, self.primalconss)
         createFollowerConstraint(self.primalmodel, probdata, self.primalvars, self.primalconss)

      # add objective constraint: accept only solutions x that are not worse than the nominal solution when using lower bounds of cost vars
      primal_obj, sense = createPrimalObjectiveExpression(probdata, self.primalvars, costlbs, designcostlbs)
      nominal = computePrimalObjUb(probdata, probdata.costs, probdata.nwdcosts)
      self.primalmodel.addCons(primal_obj <= nominal )

      self.primalmodel.setParam('numerics/feastol', self.model.getParam('numerics/feastol'))
      self.primalmodel.setParam('numerics/dualfeastol', self.model.getParam('numerics/dualfeastol'))
      self.primalmodel.setIntParam('display/verblevel', 0)
      self.primalmodel.hideOutput()
      self.primalmodel.setBoolParam("misc/catchctrlc", False)
      self.primalmodel.setBoolParam("misc/allowstrongdualreds", False)

      # dual problem
      self.dualmodel = Model()
      self.dualvars = Variables()
      self.dualconss = Constraints()

      createDualVariables(self.dualmodel, probdata, self.dualvars, self.dualconss)
      createDualConstraints(self.dualmodel, probdata, self.dualvars, self.dualconss, costs=costubs, designcost=designcostubs)

      self.dualmodel.setParam('numerics/feastol', self.model.getParam('numerics/feastol'))
      self.dualmodel.setParam('numerics/dualfeastol', self.model.getParam('numerics/dualfeastol'))
      self.dualmodel.setIntParam('display/verblevel', 0)
      self.dualmodel.hideOutput()
      self.dualmodel.setBoolParam("misc/catchctrlc", False)
      self.dualmodel.setBoolParam("misc/allowstrongdualreds", False)
      return

   def presolexec(self, nrounds, presoltiming) -> dict:
      ''' solve primal and dual problem with modified objective function to compute variable bounds '''

      result_dict = dict()
      result_dict["result"] = SCIP_RESULT.DIDNOTFIND

      model: Model = self.model
      nnewbds = 0

      # primal
      primalmodel = self.primalmodel
      primalvars = self.primalvars

      # origvars
      flowvars = self.vars.flowvars
      designvars = self.vars.designvars

      # copy bounds:
      primalmodel.freeTransform()
      { primalmodel.chgVarLb(primalvar, origvar.getLbGlobal()) for origvar, primalvar in zip(flowvars, primalvars.flowvars) }
      { primalmodel.chgVarUb(primalvar, origvar.getUbGlobal()) for origvar, primalvar in zip(flowvars, primalvars.flowvars) }
      { primalmodel.chgVarLb(primalvar, origvar.getLbGlobal()) for origvar, primalvar in zip(designvars, primalvars.designvars) if origvar is not None }
      { primalmodel.chgVarUb(primalvar, origvar.getUbGlobal()) for origvar, primalvar in zip(designvars, primalvars.designvars) if origvar is not None }

      for var, origvar in zip(primalvars.flowvars + primalvars.designvars, flowvars + designvars):
         if var is None:
            continue
         if model.isFeasEQ(var.getLbGlobal(), var.getUbGlobal()):
            continue

         primalmodel.freeTransform()
         primalmodel.setObjective(var, sense="minimize")

         try:
            #with suppress_print():
            primalmodel.optimize()
            val = primalmodel.getSolObjVal(primalmodel.getBestSol())
            infeasible, tightened = model.tightenVarLbGlobal(origvar, val)
            assert( not infeasible )
            nnewbds += 1 if tightened else 0
         except Exception:
            pass

         primalmodel.freeTransform()
         primalmodel.setObjective(var, sense="maximize")

         try:
            #with suppress_print():
            primalmodel.optimize()
            val = primalmodel.getSolObjVal(primalmodel.getBestSol())
            infeasible, tightened = model.tightenVarUbGlobal(origvar, val)
            assert( not infeasible )
            nnewbds += 1 if tightened else 0
         except Exception:
            pass


      # dual
      dualmodel = self.dualmodel
      dualvars = self.dualvars

      # origvars
      alphavars = self.vars.alphavars
      betavars = self.vars.betavars

      # copy bounds:
      dualmodel.freeTransform()
      { dualmodel.chgVarLb(dualvar, origvar.getLbLocal()) for origvar, dualvar in zip(alphavars.values(), dualvars.alphavars.values()) }
      { dualmodel.chgVarUb(dualvar, origvar.getUbLocal()) for origvar, dualvar in zip(alphavars.values(), dualvars.alphavars.values()) }
      { dualmodel.chgVarLb(dualvar, origvar.getLbLocal()) for origvar, dualvar in zip(betavars, dualvars.betavars) if origvar is not None }
      { dualmodel.chgVarUb(dualvar, origvar.getUbLocal()) for origvar, dualvar in zip(betavars, dualvars.betavars) if origvar is not None }

      for var, origvar in zip(list(dualvars.alphavars.values()) + dualvars.betavars, list(alphavars.values()) + betavars):
         if var is None:
            continue
         if model.isFeasEQ(var.getLbGlobal(), var.getUbGlobal()):
            continue

         dualmodel.freeTransform()
         dualmodel.setObjective(var, sense="minimize")

         try:
            with suppress_print():
               dualmodel.optimize()
            val = dualmodel.getSolObjVal(dualmodel.getBestSol())
            infeasible, tightened = model.tightenVarLbGlobal(origvar, val)
            assert( not infeasible )
            nnewbds += 1 if tightened else 0
         except Exception:
            pass

         dualmodel.freeTransform()
         dualmodel.setObjective(var, sense="maximize")

         try:
            with suppress_print():
               dualmodel.optimize()
            val = dualmodel.getSolObjVal(dualmodel.getBestSol())
            infeasible, tightened = model.tightenVarUbGlobal(origvar, val)
            assert( not infeasible )
            nnewbds += 1 if tightened else 0
         except Exception:
            pass


      result_dict["nnewchgbds"] = nnewbds
      print(nnewbds)
      if nnewbds > 0:
         result_dict["result"] = SCIP_RESULT.SUCCESS

      return result_dict

class UnionFind:
   def __init__(self, vertices):
      # Initially, each vertex is its own parent (its own set)
      self.parent = {v: v for v in vertices}
      self.rank = {v: 0 for v in vertices}

   def find(self, node):
      # Path compression: make the tree flatter to speed up future lookups
      if self.parent[node] != node:
         self.parent[node] = self.find(self.parent[node])
      return self.parent[node]

   def union(self, u, v):
      root_u = self.find(u)
      root_v = self.find(v)

      # If they share the same root, they are already connected (cycle detected)
      if root_u == root_v:
         return False

      # Union by rank: attach the smaller tree under the root of the larger tree
      if self.rank[root_u] > self.rank[root_v]:
         self.parent[root_v] = root_u
      elif self.rank[root_u] < self.rank[root_v]:
         self.parent[root_u] = root_v
      else:
         self.parent[root_v] = root_u
         self.rank[root_u] += 1

      return True

def kruskal_mst(sources, targets, costs):
   """
   Finds the Minimum Spanning Tree from three parallel lists of edges.
   """
   # 1. Identify all unique vertices
   vertices = set(sources + targets)
   uf = UnionFind(vertices)

   # 2. Group the lists into edges and sort them by cost
   # Putting 'costs' first in the zip makes it the primary sorting key
   edges = sorted(zip(costs, sources, targets))

   mst = []
   total_cost = 0

   # 3. Iterate through sorted edges
   for cost, u, v in edges:
      # If joining u and v does not create a cycle, add the edge to the MST
      if uf.union(u, v):
         mst.append((u, v, cost))
         total_cost += cost

         # Optimization: Stop early if the MST is complete
         # A spanning tree always has exactly (number of vertices - 1) edges
         if len(mst) == len(vertices) - 1:
            break

   return mst, total_cost
class Maxeffpresol(Presol):
   ''' presolver computing worst case efficiency to bound flow variables '''

   def __init__(self, probdata: Probdata, vars: Variables) -> None:
      ''' presolver initialization method, store probdata and variables '''

      super().__init__()
      self.probdata = probdata
      self.vars = vars

   def presolexec(self, nrounds, presoltiming) -> dict:
      ''' presolver execution method, presolver computing worst case efficiency to bound flow variables '''

      result_dict = dict()
      result_dict["result"] = SCIP_RESULT.DIDNOTFIND

      model: Model = self.model
      probdata: Probdata = self.probdata
      flowvars = self.vars.flowvars

      # # compute product of effs smaller one for all flow vars not fixed to zero
      # maxeff = prod([ min(eff, 1) for flowvar, eff in zip(flowvars, probdata.effs) if model.isPositive(flowvar.getUbLocal()) ])

      # # mst via kruskal
      # srcs = [ source for flowvar, source in zip(flowvars, probdata.sources) if model.isPositive(flowvar.getUbLocal()) ]
      # trgts = [ target for flowvar, target in zip(flowvars, probdata.targets) if model.isPositive(flowvar.getUbLocal()) ]
      # logeffs = [ log(min(eff, 1)) for flowvar, eff in zip(flowvars, probdata.effs) if model.isPositive(flowvar.getUbLocal()) ]
      # mst_edges, min_cost = kruskal_mst(srcs, trgts, logeffs)

      # only take longest path smallest effs
      effs = [ min(eff, 1) for flowvar, eff in zip(flowvars, probdata.effs) if model.isPositive(flowvar.getUbLocal()) ]
      effs.sort()
      maxpathlen = probdata.timesteps + int(probdata.n / probdata.timesteps) - 1
      maxpeff = prod(effs[:maxpathlen])

      # sum over all negative supplies
      totaldemand = sum([ min(0, supply) for supply in probdata.supplies ])

      if model.isZero(maxpeff):
         return result_dict

      if model.isInfinity(- 1 / maxpeff * totaldemand):
         return result_dict

      newub = - 1 / maxpeff * totaldemand

      nnewubs = sum( tightened for _, tightened in
                    [ model.tightenVarUb(var, newub)
                     for var in flowvars
                     if model.getTransformedVar(var).getStatus() != "MULTAGGR" ] )

      result_dict["nnewchgbds"] = nnewubs
      if nnewubs > 0:
         result_dict["result"] = SCIP_RESULT.SUCCESS

      return result_dict
