"""
This file is part of the program RODES:
Robust Optimization for the Design of Energy Systems

Content: functions to create primal-dual model in pyscipopt

Year: 2025-2026

Authors: Jonas Alker,
         Henri Lefebvre
"""

import time
from pyscipopt import Model
from probdata import Probdata, Variables, Constraints

from generate_primal import createVarsNominal, createConssNominal, createPrimalObjectiveExpression
from generate_dual import createDualVariables, createDualConstraints, createDualObjectiveExpression


def createNominalPrimalDualProblem(model: Model, probdata: Probdata, costs=None, designcosts=None):
   '''This model minimizes the dual objective subject to optimality conditions

   (should equal the optimal objective value of the primal and of the dual)
   '''

   print("creating nominal primal-dual problem...")
   start = time.time()

   vars = Variables()
   conss = Constraints()

   # use nominal costs
   if costs == None:
      costs = probdata.costs
   if designcosts == None:
      designcosts = probdata.nwdcosts

   # primal
   createVarsNominal(model, probdata, vars, conss)
   createConssNominal(model, probdata, vars, conss)

   # dual
   createDualVariables(model, probdata, vars, conss)
   createDualConstraints(model, probdata, vars, conss, costs, designcosts)

   # strong duality constraint
   primal_objective, primal_sense = createPrimalObjectiveExpression(probdata, vars, costs, designcosts)
   dual_objective, dual_sense = createDualObjectiveExpression(model, probdata, vars)

   model.addCons(primal_objective <= dual_objective)

   model.setObjective(dual_objective, sense = "minimize")

   print(f"... done - ({time.time() - start:.2f}s)\n")

   return vars, conss
