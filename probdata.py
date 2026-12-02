"""
This file is part of the program RODES:
Robust Optimization for the Design of Energy Systems

Content: Probdata class definition
         converts graph such that model constraints and variables can easily be produced from probdata

Year: 2025-2026

Author: Jonas Alker
"""

import sys
import time
import gzip

from graph import Graph, LARGE_SUPPLY
from itertools import product
from enum import Enum


class LeaderConstraint(Enum):
   ''' describes the constraints on the leader variables
      , i.e., which cost variables are allowed to choose to satisfy the follower constraint
      remaining leader variables will be fixed to nominal values '''
   DEBUG = 1
   ONLY_DESIGN_BOILER = 2
   ONLY_DESIGN_HEATPUMP = 3
   ONLY_DESIGN_STORAGE = 4
   ALL_DESIGN = 5
   ALL_COST = 6
   ONLY_ELECTRICITY = 7
   ONLY_GAS = 8
   ONLY_DESIGN_BOILER_HEATPUMP = 9

class FollowerConstraint(Enum):
   ''' describes the constraints on the follower variables
      an optimal solution of the primal problem should satisfy the follower constraint '''
   NO_BOILER = 1
   NO_HEATPUMP = 2
   NO_STORAGE = 3
   SPARSITY = 4

class Norm(Enum):
   ''' norm to model bilevel objective '''
   LINF = 1
   L1 = 2
   L2 = 3


class Variables():
   ''' stores all problem variables '''

   def __init__(self):
      ''' init data fields for all problem variables
       objective: variable,
       alphavars: dict of variables with node names as keys,
       other: list of variables  '''

      # vars - leader
      self.costvars = None
      self.designcostvars = None
      self.objective = None

      # vars - primal
      self.flowvars = None
      self.designvars = None

      # vars - dual
      self.alphavars = None
      self.betavars = None

      # complementarity
      self.KKTflowauxvars = None
      self.KKTcapauxvars = None
      self.KKTflowvarauxvars = None
      self.KKTdesignvarauxvars = None

      self.primalobjval = None
      return


class Constraints():
   ''' stores all problem constraints '''

   def initconss(self) -> None:
      ''' init data fields for all problem constraints '''

      # primal
      self.flowconss = None
      self.capacityconss = None

      # dual
      self.dualflowconss = None
      self.dualdesignconss = None

      # bilevel
      self.leaderconss = None
      self.followerconss = None
      self.objectiveconss = None
      self.strongdualitycons = None

      # complementarity
      self.KKTflowconss = None
      self.KKTcapconss = None
      self.KKTflowvarconss = None
      self.KKTdesignvarconss = None

      return


class Probdata:
   ''' create Probdata from given basic graph and problem specific data
      probdata stores information about norm, leader and follower constraints for the bilevel problem
      store timeexpanded network with sources, targets, efficiencies, costs, and corresponding basic edge
      build storage data to connect different timesteps '''

   def __init__(self, graph: Graph,
                leader_constraint: LeaderConstraint,
                follower_constraint: FollowerConstraint,
                norm: Norm,
                use_big_M: bool = False,
                use_SOS1: bool = False,
                use_valuefunc: bool = False,
                kilowatt = 10000,
                euro = 1000):

      # scaling kilowatt: 1 is kWh, 1000 is MWh
      self.kilowatt = kilowatt
      # scaling euro: 1 is cost in €, 1000 is cost in 1000€
      self.euro = euro

      # problem specific data
      self.leader_constraint: LeaderConstraint = leader_constraint
      self.follower_constraint: FollowerConstraint = follower_constraint
      self.norm: Norm = norm
      self.use_big_M: bool = use_big_M
      self.use_SOS1: bool = use_SOS1
      self.use_valuefunc: bool = use_valuefunc

      # size of timeexpanded network
      if graph.usenwdesigns:
         self.n = graph.n
         self.m = graph.m
         self.ndesign = graph.ndesign
         self.timesteps = 1
         # dont use scaling on nwd instances
         self.kilowatt = 1
         self.euro = 1
      else:
         self.n = graph.n * graph.timesteps
         self.m = (graph.m + 2 * graph.nstorage) * graph.timesteps
         self.timesteps = graph.timesteps

      self.minflowswitches = 0.1 # in range (0, 1), only used with FollowerConstraint.Sparsity

      print(f"\nNumber of Nodes: \t{graph.n}")
      print(f"Number of Edges: \t{graph.m}")
      print(f"Number of Storages: \t{graph.nstorage}")
      print(f"Number of Timesteps: \t{graph.timesteps}\n")

      # data for timeexpanded network
      self.nodes = list()
      self.supplies = list()
      self.sources = list()
      self.targets = list()
      self.effs = list()
      self.costs = list()
      self.edgeindex = list() # referring to original graph (unique per timestep)

      # data for basic network
      self.nwdcosts = list()
      self.edgenames = list()
      self.capacity = list() # capacity = -1 for uncapacitated
      self.unconstrained = list() # list of bools, true means no capacity variable shall be created

      # fill datafields
      self.createNodeData(graph, self.kilowatt, self.euro)
      self.createTimeexpandedEdgeData(graph, self.kilowatt, self.euro)
      self.createBasicEdgeData(graph, self.kilowatt, self.euro)
      self.createStorageData(graph, self.kilowatt, self.euro)

      self.checkData(graph)



   ''' create Probdata fields concerning nodes '''
   def createNodeData(self, graph, kilowatt=1, euro=1):
      # nodes:
      self.nodes = [f"{node}_{t}" for t, node in product(range(graph.timesteps), graph.nodes)]
      # supplies:
      for t, (node, prop) in product(range(graph.timesteps), graph.nodes.items()):
         if "supply" in prop:
            supply = prop["supply"]
         else:
            supply = prop["supplyseries"][t]

         # do scale not infinite supplies
         if supply < LARGE_SUPPLY:
            supply = supply / kilowatt

         self.supplies.append(supply)


   ''' create Probdata fields edges in timeexpanded network '''
   def createTimeexpandedEdgeData(self, graph, kilowatt=1, euro=1):
      # sources:
      self.sources = [f"{source}_{t}" for t, (source, target) in product(range(graph.timesteps), graph.edges)]
      # targets:
      self.targets = [f"{target}_{t}" for t, (source, target) in product(range(graph.timesteps), graph.edges)]
      # efficiencies:
      for t, ((source, target), prop) in product(range(graph.timesteps), graph.edges.items()):
         if "efficiency" in prop:
            eff = prop["efficiency"]
         else:
            eff = prop["efficiencyseries"][t]
         self.effs.append(eff)
      #self.effs = [prop["efficiency"] for t, ((source, target), prop) in product(range(graph.timesteps), graph.edges.items())]
      # costs:
      for t, ((source, target), prop) in product(range(graph.timesteps), graph.edges.items()):
         if "cost" in prop:
            cost = prop["cost"] * kilowatt / euro
         else:
            cost = prop["costseries"][t] * kilowatt / euro
         self.costs.append(cost)
      # indizes:
      if graph.usenwdesigns:
         self.edgeindex = [int(prop["nwdindex"]) - 1 for k, ((source, target), prop) in enumerate(graph.edges.items())]
      else:
         self.edgeindex = [k for k, ((source, target), prop) in enumerate(graph.edges.items())] * graph.timesteps
         self.ndesign = len(self.edgeindex)


   ''' create Probdata fields edges in basic network '''
   def createBasicEdgeData(self, graph, kilowatt=1, euro=1):
      if graph.usenwdesigns:
         # network design cost:
         self.nwdcosts = [prop["nwdcost"] for id, prop in graph.nwdesigns.items()]
         # names of edges:
         self.edgenames = [id for id, prop in graph.nwdesigns.items()]
         # maximum capacity for design variables
         for id, prop in graph.nwdesigns.items():
            if "capacity" in prop:
               cap = prop["capacity"]
         self.capacity.append(cap)
      else:
         # network design cost:
         self.nwdcosts = [prop["nwdcost"] * kilowatt / euro for (source, target), prop in graph.edges.items()]
         # names of edges:
         self.edgenames = [source + "_" + target for (source, target), prop in graph.edges.items()]
         # maximum capacity for design variables
         for (source, target), prop in graph.edges.items():
            if "capacity" in prop:
               cap = prop["capacity"] / kilowatt
            else:
               cap = -1
         self.capacity.append(cap)

      # unconstrained data
      self.unconstrained = [False if nwdcost > 0 else True for nwdcost in self.nwdcosts]


   ''' extend exisiting Probdata fields for every storage in basic network
      in every timestep we add two new edges, from storage_store target, one to discharge the storage and one two keep the commodity in the storage '''
   def createStorageData(self, graph, kilowatt=1, euro=1):
      if graph.usenwdesigns:
         return

      storage_sources = [f"{target}_{t}" for t, ((source, target), prop) in product(range(graph.timesteps), graph.edges.items()) if prop["type"] == "storage_store"]
      storage_discharge_targets = [f"{prop['commodity']}_{(t + 1) % graph.timesteps}" for t, ((source, target), prop) in product(range(graph.timesteps), graph.edges.items()) if prop["type"] == "storage_store"]
      storage_store_targets = [f"{source}_{(t + 1) % graph.timesteps}" for t, ((source, target), prop) in product(range(graph.timesteps), graph.edges.items()) if prop["type"] == "storage_store"]
      storage_discharge_effs = [prop["dischargeeff"] for t, ((source, target), prop) in product(range(graph.timesteps), graph.edges.items()) if prop["type"] == "storage_store"]
      storage_store_effs = [1.0 for t, ((source, target), prop) in product(range(graph.timesteps), graph.edges.items()) if prop["type"] == "storage_store"]
      storage_costs = [0.0 for t, ((source, target), prop) in product(range(graph.timesteps), graph.edges.items()) if prop["type"] == "storage_store"]
      storage_store_index = [graph.m + k for t, k in product(range(graph.timesteps), range(graph.nstorage))]
      storage_discharge_index = [graph.m + graph.nstorage + k for t, k in product(range(graph.timesteps), range(graph.nstorage))]
      storage_nwdcosts = [0.0 for (source, target), prop in graph.edges.items() if prop["type"] == "storage_store"]
      storage_unconstrained = [True for (source, target), prop in graph.edges.items() if prop["type"] == "storage_store"]
      storage_discharge_edgenames =  [target + "_discharge" for (source, target), prop in graph.edges.items() if prop["type"] == "storage_store"]
      storage_store_edgenames =  [target + "_store" for (source, target), prop in graph.edges.items() if prop["type"] == "storage_store"]

      # append storage edges to edge information
      self.sources += 2*storage_sources
      self.targets += storage_store_targets + storage_discharge_targets
      self.costs += 2* storage_costs
      self.effs += storage_store_effs + storage_discharge_effs
      self.edgeindex += storage_store_index + storage_discharge_index
      self.nwdcosts += 2*storage_nwdcosts
      self.edgenames+= storage_store_edgenames + storage_discharge_edgenames
      self.unconstrained += 2*storage_unconstrained


   ''' debugging method checking whether all datafields have the correct length '''
   def checkData(self, graph):
      assert( len(self.nodes) == self.n )
      assert( len(self.supplies) == self.n )

      assert( len(self.sources) == self.m )
      assert( len(self.targets) == self.m )
      assert( len(self.effs) == self.m )
      assert( len(self.costs) == self.m )
      assert( len(self.edgeindex) == self.m )
      if graph.usenwdesigns:
         assert( len(graph.nwdesigns) == len(self.nwdcosts) )
         assert( graph.ndesign == len(self.nwdcosts) )
      else:
         assert( len(self.nwdcosts) == graph.m + 2*graph.nstorage )
         assert( len(self.edgenames) == graph.m + 2*graph.nstorage )
         assert( len(self.unconstrained) == graph.m + 2*graph.nstorage )



def readDimacsGraph(graph: Graph, filepath: str):
   """
   Parses a graph definition file (plain text or .gz) and populates a Graph instance.
   """
   # 1. Seamlessly handle both uncompressed and gzip-compressed files
   open_func = gzip.open if filepath.endswith('.gz') else open

   # Open in 'rt' (read text) mode so gzip handles the byte-to-string decoding
   # we scan the file twice, once we obtain the network design structure, then the node and arc data
   with open_func(filepath, 'rt') as f:
      for line in f:
         line = line.strip()

         # skip comments
         if not line or line.startswith('c'):
               continue

         parts = line.split()
         line_type = parts[0]

         # problem line
         if line_type == 'p':
            assert( parts[1] == "minD" )

            nnodes = int(parts[2])
            narcs = int(parts[3])
            ndesign = int(parts[4])
            nwdcost = {}

         # nwd lines: e <id> <cap> <nwdcost>
         elif line_type == 'e':
            id = parts[1]
            nwd_props = {
               "capacity": float(parts[2]),
               "nwdcost": float(parts[3]),
            }

            assert( int(id) > 0 and int(id) <= ndesign )
            assert( nwd_props["capacity"] > 1e15 )
            graph.add_nwdedge(id, **nwd_props)

         # node line: n <node_id> <supply>
         elif line_type == 'n':
            id = parts[1]
            supply = float(parts[2])

            properties = {"supply": supply}
            graph.add_node(id, **properties)

         elif line_type == 'a':
               # Arc line format assumption:
               # a <src> <trgt> <lb> <ub> <cost> <eff> <partition_id>
               u = parts[1]
               v = parts[2]

               # Safety mechanism: ensure both nodes exist before calling add_edge
               if u not in graph.nodes:
                  graph.add_node(u)
               if v not in graph.nodes:
                  graph.add_node(v)

               edge_props = {
                  "capacity": float(parts[4]),
                  "cost": float(parts[5]),
                  "efficiency": float(parts[6]),
                  "nwdindex": int(parts[7])
               }

               graph.add_edge(u, v, **edge_props)

         else:
            print(f"unknown line start: <{line_type}> when reading file" + filepath)
            sys.exit(2)

   return


''' read instance and return graph object'''
def readInstance(file, timesteps=1):
   print(f"reading instance from {file} ...")
   start = time.time()

   graph = Graph()
   graph.set_timesteps(1)
   graph.usenwdesigns = True
   readDimacsGraph(graph, file)

   print(f"... done - ({time.time() - start:.2f}s)")
   return graph
