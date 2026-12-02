"""
This file is part of the program RODES:
Robust Optimization for the Design of Energy Systems

Content: main file, reading command line, setting up solvers and formulations
Year: 2025-2026

Authors: Jonas Alker,
         Henri Lefebvre
"""

import getopt
import sys, os
from pyscipopt import Model, SCIP_PRESOLTIMING, SCIP_HEURTIMING, SCIP_PROPTIMING
from enum import Enum

from graph import Graph
from probdata import FollowerConstraint, Probdata, LeaderConstraint, Norm, Variables, Constraints, readInstance
from generate_primal import createNominalPrimalProblem, solveSCIPModel
from generate_dual import createNominalDualProblem
from generate_primal_dual import createNominalPrimalDualProblem
from generate_bilevel import createBilevelProblemByStrongDualityReformulation, createBilevelProblemByKKTReformulation, writeCostChanges, createBilevelProblemByValueReformulation
from check_sol import checkSolKKT, checkSolPrimalConss, checkSolDualConss, checkSolStrongDuality

from presolvers import OBBT, CycleCard, Flowprop, Designprop, DesignMinpresol, Alphapresol, Betapresol, Leaderprop, SDLinear, DualconsCard, Maxeffpresol
from heuristics import Follower, LPLeader, StrongDualHeur
from separators import Strongdual
from constraints import ConshdlrValue

class ProblemType(Enum):
   PRIMAL = 1
   DUAL = 2
   PRIMALDUAL = 3
   BILEVEL_SD_NLP = 4
   BILEVEL_KKT_NLP = 5
   BILEVEL_KKT_MILP = 6
   BILEVEL_KKT_SOS1 = 7
   BILEVEL_VALUE = 8
   BILEVEL_KKT_SD = 9

DEFAULT_FILE = None
DEFAULT_TIMESTEPS = 1
DEFAULT_PROBLEM_TYPE = ProblemType.PRIMAL
DEFAULT_LEADER_CONSTRAINT = LeaderConstraint.ONLY_DESIGN_BOILER
DEFAULT_FOLLOWER_CONSTRAINT = FollowerConstraint.NO_BOILER
DEFAULT_NORM = Norm.LINF

''' print usage information '''
def printUsage():
   print("Usage: python main.py -f <file> [options]")
   print()
   print("Options:")
   print("  -f, --file <file>        input file in DIMACS network design format (required)")
   print("  -t, --timesteps <int>    number of timesteps (default: 1)")
   print("  -T, --timelimit <int>    time limit in seconds (default: no limit)")
   print("  -p, --problem <type>     problem type (default: primal)")
   print("  -L, --Leader <cons>      leader constraint (default: boiler)")
   print("  -F, --Follower <cons>    follower constraint (default: boiler)")
   print("  -n, --norm <norm>        norm for the cost change (default: linf)")
   print("  -l, --solution <file>    initial solution file (default: none)")
   print("  -u, --userplugins <arg>  custom SCIP plugins, pass 'off' to disable (default: on)")
   print("  -h, --help               show this help and exit")
   print()
   print("Values for -p: primal, dual, primaldual, bilevel_sd_nlp, bilevel_kkt_nlp,")
   print("               bilevel_kkt_milp, bilevel_kkt_sos1, bilevel_value, bilevel_kkt_sd")
   print("Values for -L: debug, boiler, heatpump, storage, alldesign, allcost,")
   print("               electricity, gas, boilerheatpump")
   print("Values for -F: boiler, heatpump, storage, sparsity")
   print("Values for -n: linf, l1, l2")
   print()
   print("DIMACS network design instances require -F sparsity, usually combined with")
   print("-L alldesign or -L allcost.")
   print()
   print("Example:")
   print("  python main.py -f instance.dmx -p bilevel_kkt_milp -L alldesign -F sparsity -n l1")


''' read command line, parse input file and number of timesteps and return those parameters '''
def readCommandLine(argv):
   file = DEFAULT_FILE
   timesteps = DEFAULT_TIMESTEPS
   problem_type = DEFAULT_PROBLEM_TYPE
   leader_constraint = DEFAULT_LEADER_CONSTRAINT
   follower_constraint = DEFAULT_FOLLOWER_CONSTRAINT
   norm = DEFAULT_NORM
   initsol = None
   timelimit = -1
   userplugins = True

   try:
      opts, _ = getopt.getopt(argv,"hf:t:T:p:L:F:n:l:u:",["help", "file=", "timesteps=", "timelimit=", "problem=", "Leader=", "Follower=", "norm=", "solution=", "userplugins="])
   except getopt.GetoptError as err:
      print(f"Error: {err}\n")
      printUsage()
      sys.exit(2)

   for opt, arg in opts:
      if opt in ("-h", "--help"):
         printUsage()
         sys.exit()
      elif opt in ("-f", "--file"):
         file = arg
      elif opt in ("-t", "--timesteps"):
         timesteps = int(arg)
      elif opt in ("-T", "--timelimit"):
         timelimit = int(arg)
      elif opt in ("-l", "--solution"):
         initsol = arg
      elif opt in ("-p", "--problem"):
         match arg:
            case "primal": problem_type = ProblemType.PRIMAL
            case "dual": problem_type = ProblemType.DUAL
            case "primaldual": problem_type = ProblemType.PRIMALDUAL
            case "bilevel_sd_nlp": problem_type = ProblemType.BILEVEL_SD_NLP
            case "bilevel_kkt_nlp": problem_type = ProblemType.BILEVEL_KKT_NLP
            case "bilevel_kkt_milp": problem_type = ProblemType.BILEVEL_KKT_MILP
            case "bilevel_kkt_sos1": problem_type = ProblemType.BILEVEL_KKT_SOS1
            case "bilevel_value": problem_type = ProblemType.BILEVEL_VALUE
            case "bilevel_kkt_sd": problem_type = ProblemType.BILEVEL_KKT_SD
            case _: raise AttributeError("Unknown value for option --problem, given: " + str(arg))
      elif opt in ("-L", "--Leader"):
         match arg:
            case "debug": leader_constraint = LeaderConstraint.DEBUG
            case "boiler": leader_constraint = LeaderConstraint.ONLY_DESIGN_BOILER
            case "heatpump": leader_constraint = LeaderConstraint.ONLY_DESIGN_HEATPUMP
            case "storage": leader_constraint = LeaderConstraint.ONLY_DESIGN_STORAGE
            case "alldesign": leader_constraint = LeaderConstraint.ALL_DESIGN
            case "allcost": leader_constraint = LeaderConstraint.ALL_COST
            case "electricity": leader_constraint = LeaderConstraint.ONLY_ELECTRICITY
            case "gas": leader_constraint = LeaderConstraint.ONLY_GAS
            case "boilerheatpump": leader_constraint = LeaderConstraint.ONLY_DESIGN_BOILER_HEATPUMP
            case _: raise AttributeError("Unknown value for option --leader, given: " + str(arg))
      elif opt in ("-F", "--Follower"):
         match arg:
            case "boiler": follower_constraint = FollowerConstraint.NO_BOILER
            case "heatpump": follower_constraint = FollowerConstraint.NO_HEATPUMP
            case "storage": follower_constraint = FollowerConstraint.NO_STORAGE
            case "sparsity": follower_constraint = FollowerConstraint.SPARSITY
            case _: raise AttributeError("Unknown value for option --leader, given: " + str(arg))
      elif opt in ("-n", "--norm"):
         match arg:
            case "linf": norm = Norm.LINF
            case "l1": norm = Norm.L1
            case "l2": norm = Norm.L2
            case _: raise AttributeError("Unknown value for option --norm, given: " + str(arg))
      elif opt in ("-u", "--userplugins"):
         if arg.lower() in ["off", "false"]:
            userplugins = False
         else:
            print(f"user plugins activated, unknown option for flag {opt}: {arg}")

   if file is None:
      print("Error: no input file given.\n")
      printUsage()
      sys.exit(2)

   print(f"Input file: {file}")
   print(f"Number of timesteps: {timesteps}\n")

   return file, timesteps, problem_type, leader_constraint, follower_constraint, norm, initsol, timelimit, userplugins


def includePresolvers(model: Model, probdata: Probdata, vars: Variables) -> None:
   ''' include all custom presolvers/propagators and sets parameters like frequency/priority '''

   leaderprop = Leaderprop(probdata, vars)
   model.includeProp(leaderprop, "leaderprop",
                       "tightening leader variable bounds based on primalbound",
                       presolpriority=536870911, presolmaxrounds=-1, proptiming=SCIP_PROPTIMING.BEFORELP,
                       presoltiming=SCIP_PRESOLTIMING.FAST, priority=10000, freq=1, delay=True)

   designprop = Designprop(probdata, vars)
   model.includeProp(designprop, "designprop",
                       "tightening design variable bounds based on primal solution",
                       presolpriority=100000000, presolmaxrounds=-1, proptiming=SCIP_PROPTIMING.BEFORELP,
                       presoltiming=SCIP_PRESOLTIMING.MEDIUM, priority=10000, freq=1, delay=True)

   flowprop = Flowprop(probdata, vars)
   model.includeProp(flowprop, "flowprop",
                       "tightening flow variables based on graph",
                       presolpriority=100000000, presolmaxrounds=0, proptiming=SCIP_PROPTIMING.BEFORELP,
                       presoltiming=SCIP_PRESOLTIMING.FAST, priority=10000, freq=-1, delay=True)

   designminpresol = DesignMinpresol(probdata, vars)
   model.includePresol(designminpresol, "designminpresol",
                       "minimizing design variable upper bounds based on flow",
                       priority=9000000, maxrounds=-1, timing=SCIP_PRESOLTIMING.FAST)

   betapresol = Betapresol(probdata, vars)
   model.includePresol(betapresol, "betapresol",
                       "tightening beta variable bounds",
                       priority=100000000, maxrounds=0, timing=SCIP_PRESOLTIMING.FAST)

   alphapresol = Alphapresol(probdata, vars)
   model.includePresol(alphapresol, "alphapresol",
                       "tightening alpha variable bounds",
                       priority=9000000, maxrounds=0, timing=SCIP_PRESOLTIMING.FAST)

   strongdualpresol = SDLinear(probdata, vars)
   model.includePresol(strongdualpresol, "sdlinear",
                       "create linear relaxation of strong duality cons",
                       priority=9000000, maxrounds=0, timing=SCIP_PRESOLTIMING.FAST)

   dualconscard = DualconsCard(probdata, vars)
   model.includePresol(dualconscard, "dualconscard",
                       "add dual constraint sos1 or cardinality cons",
                       priority=9000000, maxrounds=0, timing=SCIP_PRESOLTIMING.MEDIUM)

   sepa = Strongdual(probdata, vars)
   model.includeSepa(sepa, "sdlinear",
                     "bound dual objective based on primal objective bounds",
                     priority=10000000, freq=-1)

   cyclecard = CycleCard(probdata, vars) # we generate cycle cons in createProblem directly
   model.includePresol(cyclecard, "Cycle",
                       "presolver finding cycles and adding ardinality cuts",
                       priority=536870911, maxrounds=0, timing=SCIP_PRESOLTIMING.FAST)

   maxeffpresol = Maxeffpresol(probdata, vars)
   model.includePresol(maxeffpresol, "maxeffpresol",
                       "presolver computing worst case efficiency to bound flow variables",
                       priority=1000, maxrounds=1, timing=SCIP_PRESOLTIMING.FAST)

   obbt = OBBT(probdata, vars)
   model.includePresol(obbt, "obbt",
                       "obbt presolving",
                       priority=1000, maxrounds=0, timing=SCIP_PRESOLTIMING.EXHAUSTIVE)
   return


def includeHeuristics(model: Model, probdata: Probdata, vars: Variables) -> None:
   ''' include all custom heuristics and sets parameters like frequency/priority '''

   strongdual = StrongDualHeur(probdata, vars, timelimit=10, feasfreq=-1)
   model.includeHeur(strongdual, "strongdual",
                     "strong duality heuristic", "D",
                     priority=9000000, freq=-1, freqofs=0, maxdepth=-1,
                     timingmask=SCIP_HEURTIMING.BEFORENODE, usessubscip=True)

   strongdualinit = StrongDualHeur(probdata, vars, timelimit=10)
   model.includeHeur(strongdualinit, "strongdualinit",
                     "strong duality heuristic (before presol)", "D",
                     priority=9000000, freq=-1, freqofs=0, maxdepth=-1,
                     timingmask=SCIP_HEURTIMING.BEFOREPRESOL, usessubscip=True)

   follower = Follower(probdata, vars, feasfreq=30)
   model.includeHeur(follower, "follower",
                     "follower heuristic", "F",
                     priority=9000000, freq=1, freqofs=0, maxdepth=30,
                     timingmask=SCIP_HEURTIMING.BEFORENODE, usessubscip=True)

   followerinit = Follower(probdata, vars)
   model.includeHeur(followerinit, "followerinit",
                     "follower heuristic (before presol)", "F",
                     priority=9000000, freq=1, freqofs=0, maxdepth=-1,
                     timingmask=SCIP_HEURTIMING.BEFOREPRESOL, usessubscip=True)

   lpleaderroot = LPLeader(probdata, vars, feasfreq=10, timelimit=10)
   model.includeHeur(lpleaderroot, "lpleaderroot",
                     "fix leader variables to current LP values heuristic in root node", "L",
                     priority=10000000, freq=1, freqofs=0, maxdepth=0,
                     timingmask=SCIP_HEURTIMING.DURINGLPLOOP, usessubscip=True)

   lpleader = LPLeader(probdata, vars, feasfreq=100, timelimit=10)
   model.includeHeur(lpleader, "lpleader",
                     "fix leader variables to current LP values heuristic", "L",
                     priority=10000000, freq=1, freqofs=0, maxdepth=100,
                     timingmask=SCIP_HEURTIMING.AFTERLPNODE, usessubscip=True)
   return


def writeDecFile(model: Model, probdata: Probdata, problem_type: ProblemType, conss: Constraints, filename: str) -> None:

   # no useful decomposition for single-level problems
   if problem_type in [ProblemType.PRIMAL, ProblemType.DUAL, ProblemType.PRIMALDUAL]:
      return

   with open(filename, "w") as f:
      f.write(f"NBLOCKS\n{2}\n")

      # followerblock, primal conss & followerconss
      f.write("BLOCK 0\n")

      for cons in conss.flowconss + conss.capacityconss:
         if cons is not None:
            f.write(cons.name + "\n")
      for cons in conss.followerconss:
         if cons is not None:
            f.write(cons.name + "\n")

      # leader block, dual conss & leaderconss & objective
      f.write("BLOCK 1\n")

      for cons in conss.dualflowconss + conss.dualdesignconss + conss.leaderconss:
         if cons is not None:
            f.write(cons.name + "\n")
      for cons in conss.objectiveconss:
         if cons is not None:
            f.write(cons.name + "\n")


      # connecting conss, optimality conditions
      f.write("MASTERCONSS\n")

      if problem_type == ProblemType.BILEVEL_SD_NLP:
         assert(conss.strongdualitycons is not None)
         for cons in conss.strongdualitycons:
            if cons is not None:
               f.write(cons.name + "\n")

      elif problem_type in [ProblemType.BILEVEL_KKT_NLP, ProblemType.BILEVEL_KKT_MILP, ProblemType.BILEVEL_KKT_SOS1]:
         for cons in conss.KKTflowconss + conss.KKTcapconss + conss.KKTflowvarconss + conss.KKTdesignvarconss:
            if cons is not None:
               f.write(cons.name + "\n")
      else:
         raise RuntimeError("Unknown problem type.")

   return

from pyscipopt import Eventhdlr, SCIP_EVENTTYPE
import pandas as pd
from pathlib import Path
class RootLPExtractor(Eventhdlr):
   def __init__(self, prefix):
      super().__init__()
      self.prefix = prefix
      Path(prefix).mkdir(parents=True, exist_ok=True)
      self.cnt = 0

   def eventinit(self):
      # subscribe to the event: first LP at root solved
      self.model.catchEvent(SCIP_EVENTTYPE.LPSOLVED, self)

   def eventexit(self):
      # unsubscribe when handler exits
      self.model.dropEvent(SCIP_EVENTTYPE.LPSOLVED, self)

   def eventexec(self, event):

      node = self.model.getCurrentNode()
      if node.getDepth() != 0:
         return

      self.model.writeLP(f"{self.prefix}/lp_file_{self.cnt}.lp")
      self.cnt += 1
      return

if __name__ == "__main__":

   # define input data
   file, timesteps, problem_type, leader_constraint, follower_constraint, norm, initsol, timelimit, userplugins = readCommandLine(sys.argv[1:])

   # read the instance and build basic network
   graph: Graph = readInstance(file, timesteps)

   os.makedirs("graphs", exist_ok=True)
   graph.print_dimacs(f"graphs/factory_{timesteps}.dmx")
   os.makedirs("nwdgraphs", exist_ok=True)
   graph.print_dimacs_nwd(f"nwdgraphs/factory_{timesteps}.dmx")

   model = Model()
   model.printVersion()
   model.printExternalCodeVersions()

   if timelimit > 0:
      model.setParam("limits/time", timelimit)

   match problem_type:
      case ProblemType.PRIMAL:

         # build timeexpanded network
         probdata = Probdata(graph, leader_constraint, follower_constraint, norm)

         # build and solve the (primal) nominal problem
         vars, conss = createNominalPrimalProblem(model, probdata)

         # try initial solution
         if initsol is not None:
            model.trySol(model.readSolFile(initsol))

         sol = solveSCIPModel(model)

         if model.getNSols() > 0:
            # check constraints
            checkSolPrimalConss(model, probdata, model, sol, vars)
         else:
            print("no solution found")


      case ProblemType.DUAL:

         # build timeexpanded network
         probdata = Probdata(graph, leader_constraint, follower_constraint, norm)

         # build and solve the dual nominal problem
         vars, conss = createNominalDualProblem(model, probdata)

         # try initial solution
         if initsol is not None:
            model.trySol(model.readSolFile(initsol))

         sol = solveSCIPModel(model)

         if model.getNSols() > 0:
            # check constraints
            checkSolDualConss(model, probdata, model, sol, vars)
         else:
            print("no solution found")


      case ProblemType.PRIMALDUAL:

         # build timeexpanded network
         probdata = Probdata(graph, leader_constraint, follower_constraint, norm)

         vars, conss = createNominalPrimalDualProblem(model, probdata)

         # try initial solution
         if initsol is not None:
            model.trySol(model.readSolFile(initsol))

         sol = solveSCIPModel(model)

         if model.getNSols() > 0:
            # check primal, dual and strong duality constraint
            # we can not guarantee that primal and dual solutions satisfy complementarity
            checkSolPrimalConss(model, probdata, model, sol, vars)
            checkSolDualConss(model, probdata, model, sol, vars)
            checkSolStrongDuality(model, probdata, model, sol, vars)

            writeCostChanges(model, probdata, sol, vars)
         else:
            print("no solution found")


      case ProblemType.BILEVEL_SD_NLP:

         # build timeexpanded network
         probdata = Probdata(graph, leader_constraint, follower_constraint, norm)

         vars, conss = createBilevelProblemByStrongDualityReformulation(model, probdata, cyclecons=userplugins)

         # try initial solution
         if initsol is not None:
            model.trySol(model.readSolFile(initsol))

         if userplugins:
            # include custom plugins
            includePresolvers(model, probdata, vars)
            includeHeuristics(model, probdata, vars)

         sol = solveSCIPModel(model)

         if model.getNSols() > 0:
            # check primal, dual and strong duality constraint
            # we can not guarantee that primal and dual solutions satisfy complementarity
            checkSolPrimalConss(model, probdata, model, sol, vars)
            checkSolDualConss(model, probdata, model, sol, vars)
            checkSolStrongDuality(model, probdata, model, sol, vars)

            writeCostChanges(model, probdata, sol, vars)
         else:
            print("no solution found")


      case ProblemType.BILEVEL_KKT_NLP:

         # build timeexpanded network
         probdata = Probdata(graph, leader_constraint, follower_constraint, norm)

         vars, conss = createBilevelProblemByKKTReformulation(model, probdata, cyclecons=userplugins)

         # try initial solution
         if initsol is not None:
            model.trySol(model.readSolFile(initsol))

         if userplugins:
            # include custom plugins
            includePresolvers(model, probdata, vars)
            includeHeuristics(model, probdata, vars)

         sol = solveSCIPModel(model)

         if model.getNSols() > 0:
            # check primal, dual, complementarity and strong duality constraint
            checkSolPrimalConss(model, probdata, model, sol, vars)
            checkSolDualConss(model, probdata, model, sol, vars)
            checkSolKKT(model, probdata, model, sol, vars)
            checkSolStrongDuality(model, probdata, model, sol, vars)

            writeCostChanges(model, probdata, sol, vars)
         else:
            print("no solution found")


      case ProblemType.BILEVEL_KKT_MILP:

         # build timeexpanded network
         probdata = Probdata(graph, leader_constraint, follower_constraint, norm, use_big_M = True)

         vars, conss = createBilevelProblemByKKTReformulation(model, probdata, cyclecons=userplugins)

         # try initial solution
         if initsol is not None:
            model.trySol(model.readSolFile(initsol))

         if userplugins:
            # include custom plugins
            includePresolvers(model, probdata, vars)
            includeHeuristics(model, probdata, vars)

         sol = solveSCIPModel(model)

         # check primal, dual, complementarity and strong duality constraint
         checkSolPrimalConss(model, probdata, model, sol, vars)
         checkSolDualConss(model, probdata, model, sol, vars)
         checkSolKKT(model, probdata, model, sol, vars)
         checkSolStrongDuality(model, probdata, model, sol, vars)

         writeCostChanges(model, probdata, sol, vars)


      case ProblemType.BILEVEL_KKT_SOS1:

         # build timeexpanded network
         probdata = Probdata(graph, leader_constraint, follower_constraint, norm, use_SOS1 = True)

         vars, conss = createBilevelProblemByKKTReformulation(model, probdata, cyclecons=userplugins)

         # try initial solution
         if initsol is not None:
            model.trySol(model.readSolFile(initsol))

         if userplugins:
            # include custom plugins
            includePresolvers(model, probdata, vars)
            includeHeuristics(model, probdata, vars)

         sol = solveSCIPModel(model)

         if model.getNSols() > 0:
            # check primal, dual, complementarity and strong duality constraint
            checkSolPrimalConss(model, probdata, model, sol, vars)
            checkSolDualConss(model, probdata, model, sol, vars)
            checkSolKKT(model, probdata, model, sol, vars)
            checkSolStrongDuality(model, probdata, model, sol, vars)

            writeCostChanges(model, probdata, sol, vars)
         else:
            print("no solution found")


      case ProblemType.BILEVEL_KKT_SD:

         # build timeexpanded network
         probdata = Probdata(graph, leader_constraint, follower_constraint, norm, use_SOS1 = True)

         vars, conss = createBilevelProblemByKKTReformulation(model, probdata, strong_dual=True, cyclecons=userplugins)

         # try initial solution
         if initsol is not None:
            model.trySol(model.readSolFile(initsol))

         if userplugins:
            # include custom plugins
            includePresolvers(model, probdata, vars)
            includeHeuristics(model, probdata, vars)

         sol = solveSCIPModel(model)

         if model.getNSols() > 0:
            # check primal, dual, complementarity and strong duality constraint
            checkSolPrimalConss(model, probdata, model, sol, vars)
            checkSolDualConss(model, probdata, model, sol, vars)
            checkSolKKT(model, probdata, model, sol, vars)
            checkSolStrongDuality(model, probdata, model, sol, vars)

            writeCostChanges(model, probdata, sol, vars)
         else:
            print("no solution found")


      case ProblemType.BILEVEL_VALUE:

         # build timeexpanded network
         probdata = Probdata(graph, leader_constraint, follower_constraint, norm, use_valuefunc = True)

         vars, conss = createBilevelProblemByValueReformulation(model, probdata)

         # try initial solution
         if initsol is not None:
            model.trySol(model.readSolFile(initsol))

         if userplugins:
            leaderprop = Leaderprop(probdata, vars)
            model.includeProp(leaderprop, "leaderprop",
                              "tightening leader variable bounds based on primalbound",
                              presolpriority=536870911, presolmaxrounds=-1, proptiming=SCIP_PROPTIMING.BEFORELP,
                              presoltiming=SCIP_PRESOLTIMING.FAST, priority=10000, freq=1, delay=True)

            designprop = Designprop(probdata, vars)
            model.includeProp(designprop, "designprop",
                              "tightening design variable bounds based on primal solution",
                              presolpriority=100000000, presolmaxrounds=-1, proptiming=SCIP_PROPTIMING.BEFORELP,
                              presoltiming=SCIP_PRESOLTIMING.FAST, priority=10000, freq=1, delay=True)

            flowprop = Flowprop(probdata, vars)
            model.includeProp(flowprop, "flowprop",
                              "tightening flow variables based on graph",
                              presolpriority=100000000, presolmaxrounds=-1, proptiming=SCIP_PROPTIMING.BEFORELP,
                              presoltiming=SCIP_PRESOLTIMING.FAST, priority=10000, freq=-1, delay=True)

            designminpresol = DesignMinpresol(probdata, vars)
            model.includePresol(designminpresol, "designminpresol",
                              "minimizing design variable upper bounds based on flow",
                              priority=9000000, maxrounds=-1, timing=SCIP_PRESOLTIMING.FAST)

            # include custom plugins
            includeHeuristics(model, probdata, vars)

         valuefunction = ConshdlrValue(probdata, vars)
         model.includeConshdlr(valuefunction, name="valuefunction",
                              desc="value function of follower problem",
                              enfopriority=-1000, chckpriority=-5000000, sepafreq=100)   # checkpriority smaller than -4000010 means we run after nonlinear conshdlr
         valuecons = model.createCons(valuefunction, "follower_value")
         model.addPyCons(valuecons)

         sol = solveSCIPModel(model)

         if model.getNSols() > 0:
            # check primal, dual, complementarity and strong duality constraint
            checkSolPrimalConss(model, probdata, model, sol, vars)
            # checkSolDualConss(model, probdata, model, sol, vars)
            # checkSolKKT(model, probdata, model, sol, vars)
            # checkSolStrongDuality(model, probdata, model, sol, vars)

            writeCostChanges(model, probdata, sol, vars)
         else:
            print("no solution found")

      case _:
         raise RuntimeError("Not yet implemented.")
