"""
This file is part of the program RODES:
Robust Optimization for the Design of Energy Systems

Content: Graph class definition

Year: 2025-2026

Author: Jonas Alker
"""


DEFAULT_COST = 0.0
DEFAULT_LB = 0.0
DEFAULT_UB = 1e20
DEFAULT_EFF = 1.0
DEFAULT_NWDCOST = 0.0
DEFAULT_SUPPLY = 0.0
LARGE_SUPPLY = 1e20  # sentinel for an unbounded supply

class Graph:
   ''' graph class for basic network (single timestep) '''
   def __init__(self, timesteps=1):
      # Dictionary to store nodes and their properties
      self.nodes = {}
      # Dictionary to store edges and their properties (edges are stored as tuples of nodes)
      self.edges = {}

      # Optional: Dictionary to store network design variables
      self.usenwdesigns = False
      self.nwdesigns = {}
      self.ndesign = 0

      self.n = 0
      self.m = 0
      self.timesteps = timesteps
      self.nstorage = 0

   def add_node(self, node, **properties) -> None:
      ''' Add a node with properties '''

      node = str(node)
      if "type" not in properties:
         properties["type"] = "default"
      if "supply" not in properties and "supplyseries" not in properties:
         properties["supply"] = DEFAULT_SUPPLY

      if node not in self.nodes.keys():
         self.n += 1
         if properties["type"] == "storage_out":
            self.nstorage += 1
         properties["index"] = self.n
         self.nodes[node] = properties
      else:
         self.nodes[node].update(properties)


   def add_edge(self, node1, node2, **properties) -> None:
      ''' Add an edge with properties '''

      node1 = str(node1)
      node2 = str(node2)
      if node1 not in self.nodes or node2 not in self.nodes:
         raise ValueError("Both nodes must be in the graph before adding an edge.")

      if "type" not in properties:
         properties["type"] = "default"
      if "efficiency" not in properties and "efficiencyseries" not in properties:
         properties["efficiency"] = DEFAULT_EFF
      if "capacity" not in properties:
         properties["capacity"] = DEFAULT_UB
      if "cost" not in properties and "costseries" not in properties:
         properties["cost"] = DEFAULT_COST
      if "nwdcost" not in properties:
         properties["nwdcost"] = DEFAULT_NWDCOST

      edge = tuple([node1, node2])
      if edge not in self.edges.keys():
         self.m += 1
         self.edges[edge] = properties
      else:
         self.edges[edge].update(properties)


   def add_nwdedge(self, index, **properties) -> None:
      ''' Add a node with properties '''

      if "capacity" not in properties:
         properties["capacity"] = DEFAULT_UB
      if "nwdcost" not in properties:
         properties["nwdcost"] = DEFAULT_NWDCOST

      if index not in self.nwdesigns.keys():
         self.ndesign += 1
         self.nwdesigns[index] = properties
      else:
         self.nwdesigns[index].update(properties)


   def get_node_properties(self, node):
      ''' Get the properties of a node '''

      return self.nodes.get(node, None)


   def get_edge_properties(self, node1, node2):
      ''' Get the properties of an edge '''

      edge = tuple([node1, node2])
      return self.edges.get(edge, None)


   def display(self) -> None:
      ''' Display the graph '''

      print(f"Number of timesteps: {self.timesteps}\n")
      print(f"{self.n} Nodes:")
      for node, properties in self.nodes.items():
         print(f"  {node}: {properties}")

      print(f"\n{self.m} Edges:")
      for (node1, node2), properties in self.edges.items():
         print(f"  ({node1}, {node2}): {properties}")


   def set_timesteps(self, timesteps) -> None:
      ''' Set number of timesteps '''

      self.timesteps = timesteps


   def print_dimacs(self, file: str) -> None:
      """ Print the graph in DIMACS format """

      with open(file, "w") as f:
         # header
         nnodes = self.n * self.timesteps
         nedges = (self.m + 2 * self.nstorage) * self.timesteps
         f.write(f"p min {nnodes} {nedges}\n")

         for t in range(self.timesteps):
            # node infos, like:
            # n 'v' 'supply'
            for _, properties in self.nodes.items():
               index = properties["index"] + t * self.n
               supply = 0.0
               if "supply" in properties:
                  supply = properties["supply"]
               if "supplyseries" in properties:
                  supply = properties["supplyseries"][t]

               if supply != 0.0:
                  f.write(f"n {index} {supply}\n")

         for t in range(self.timesteps):
            # arcinfos, like:
            # a 'src' 'trgt' 'lb' 'ub' 'cost' 'eff'
            for (node1, node2), properties in self.edges.items():
               source = self.nodes[node1]['index'] + t * self.n
               target = self.nodes[node2]['index'] + t * self.n
               cost = DEFAULT_COST
               lb = DEFAULT_LB
               ub = DEFAULT_UB
               eff = DEFAULT_EFF

               if "efficiency" in properties:
                  eff = properties["efficiency"]
               if "capacity" in properties:
                  ub = properties["capacity"]

               if "cost" in properties:
                  cost += properties["cost"]
               if "costseries" in properties:
                  cost += properties["costseries"][t]
               # nwdcost is cost of building one unit of capacity
               # we split the cost between the timesteps allowing to build the edge in every timestep indiviually
               if "nwdcost" in properties:
                  cost += properties["nwdcost"]# / self.timesteps

               f.write(f"a {source} {target} {lb} {ub} {cost} {eff}\n")

               if properties["type"] == "storage_store":
                  # create discharge arc to next timestep
                  source = self.nodes[node2]['index'] + t * self.n
                  commodity = properties["commodity"]
                  target = ( self.nodes[commodity]['index'] + (t + 1) * self.n ) % nnodes
                  cost = DEFAULT_COST
                  lb = DEFAULT_LB
                  ub = DEFAULT_UB
                  eff = DEFAULT_EFF
                  if "dischargeeff" in properties:
                     eff = properties["dischargeeff"]
                  f.write(f"a {source} {target} {lb} {ub} {cost} {eff}\n")

                  # create storage arc to next timestep
                  source = self.nodes[node2]['index'] + t * self.n
                  target = ( self.nodes[node1]['index'] + (t + 1) * self.n ) % nnodes
                  cost = DEFAULT_COST
                  lb = DEFAULT_LB
                  ub = DEFAULT_UB
                  eff = DEFAULT_EFF
                  f.write(f"a {source} {target} {lb} {ub} {cost} {eff}\n")


   def print_dimacs_nwd(self, file: str) -> None:
      """ Print the graph in DIMACS format for network design solver """

      with open(file, "w") as f:
         # header
         nnodes = self.n * self.timesteps
         nedges = (self.m + 2 * self.nstorage) * self.timesteps
         nwdedges = self.m + 2 * self.nstorage
         f.write(f"p minD {nnodes} {nedges} {nwdedges} \n")

         for t in range(self.timesteps):
            # node infos, like:
            # n 'v' 'supply'
            for _, properties in self.nodes.items():
               index = properties["index"] + t * self.n
               supply = 0.0
               if "supply" in properties:
                  supply = properties["supply"]
               if "supplyseries" in properties:
                  supply = properties["supplyseries"][t]

               if supply != 0.0:
                  f.write(f"n {index} {supply}\n")

         index = 0
         nstorage = 0
         for (node1, node2), properties in self.edges.items():
            # arcinfos, like:
            # a 'src' 'trgt' 'lb' 'ub' 'cost' 'eff'
            cost = DEFAULT_COST
            lb = DEFAULT_LB
            ub = DEFAULT_UB
            eff = DEFAULT_EFF
            nwdcost = DEFAULT_NWDCOST

            if "efficiency" in properties:
               eff = properties["efficiency"]
            if "capacity" in properties:
               ub = properties["capacity"]

            if "cost" in properties:
               cost += properties["cost"]
            if "costseries" in properties:
               cost += properties["costseries"][t]
            # nwdcost is cost of building one unit of capacity
            # we split the cost between the timesteps allowing to build the edge in every timestep indiviually
            if "nwdcost" in properties:
               nwdcost = properties["nwdcost"]# / self.timesteps

            index += 1
            f.write(f"e {index} {ub} {nwdcost}\n")

            for t in range(self.timesteps):
               source = self.nodes[node1]['index'] + t * self.n
               target = self.nodes[node2]['index'] + t * self.n


               f.write(f"a {source} {target} {lb} 1e+20 {cost} {eff} {index}\n")


               if properties["type"] == "storage_store":
                  # create discharge arc to next timestep
                  source = self.nodes[node2]['index'] + t * self.n
                  commodity = properties["commodity"]
                  target = ( self.nodes[commodity]['index'] + (t + 1) * self.n ) % nnodes
                  cost = DEFAULT_COST
                  lb = DEFAULT_LB
                  ub = DEFAULT_UB
                  eff = DEFAULT_EFF
                  if "dischargeeff" in properties:
                     eff = properties["dischargeeff"]

                  cap = 1e20
                  nwdcost = 0
                  if t == 0:
                     nstorage += 1
                     f.write(f"e {self.m + nstorage} {cap} {nwdcost}\n")
                  f.write(f"a {source} {target} {lb} {ub} {cost} {eff} {self.m + nstorage}\n")

                  # create storage arc to next timestep
                  source = self.nodes[node2]['index'] + t * self.n
                  target = ( self.nodes[node1]['index'] + (t + 1) * self.n ) % nnodes
                  cost = DEFAULT_COST
                  lb = DEFAULT_LB
                  ub = DEFAULT_UB
                  eff = DEFAULT_EFF
                  if t == 0:
                     nstorage += 1
                     f.write(f"e {self.m + nstorage} {cap} {nwdcost}\n")
                  f.write(f"a {source} {target} {lb} {ub} {cost} {eff} {self.m + nstorage}\n")
