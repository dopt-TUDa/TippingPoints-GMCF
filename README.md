# Tipping Points for Generalized Flows

Implementation of the tipping point model for energy system design. Given an energy network and a set of desired solutions, the code computes the smallest change to the operational and investment costs that makes a desired solution optimal for the cost-minimizing follower problem.

The models are built with [PySCIPOpt](https://github.com/scipopt/PySCIPOpt) and solved with [SCIP](https://www.scipopt.org/). The code refers to arcs as edges.

## Requirements

- Python 3.14
- SCIP 10.0
- PySCIPOpt 6.2.0

```bash
pip install pyscipopt==6.2.0
```

The PySCIPOpt wheels ship the SCIP library. If you build PySCIPOpt from source, install SCIP 10.0 first.

## The problem

### Generalized minimum cost flow

The follower problem is a generalized minimum cost flow problem on a directed graph $G = (V, A)$ with flow variables $x_a \geq 0$ and design variables $z_i \geq 0$. The sets $(\mathcal{A}_i)_{i \in Z}$ partition $A$: all arcs in $\mathcal{A}_i$ share the design variable $z_i$. The parameters are the operational cost $c_a$, the investment cost $d_i$, the efficiency $\mu_a$, and the supply or demand $b_v$ of node $v$. We write $V^+$, $V^-$, and $V^0$ for the supply, demand, and balanced nodes.

$$\begin{align*}
\min_{x,z} \quad &\sum_{a \in A} c_a x_a + \sum_{i \in Z} d_i z_i \\
\text{s.t. }&\sum_{a \in \delta^+(v)} x_a - \sum_{a \in \delta^-(v)} \mu_a x_a = b_v, &&\forall v \in V^0 \cup V^-, \\
&\sum_{a \in \delta^+(v)} x_a - \sum_{a \in \delta^-(v)} \mu_a x_a \leq b_v, &&\forall v \in V^+, \\
&0 \leq x_a \leq z_i &&\forall a \in \mathcal{A}_i,\ i \in Z.
\end{align*}$$

The first two rows are flow conservation with efficiencies on the incoming arcs; supply nodes only bound the flow injected into the network. The last row couples flow and design.

### Tipping point problem

Let $\tilde{c}$ and $\tilde{d}$ be the nominal costs, $D$ the set of desired solutions, and $C$ the set of feasible cost vectors with $(\tilde{c}, \tilde{d}) \in C$. The tipping point problem (TP) asks for the smallest cost modification that makes a desired solution optimal for the follower problem:

$$\begin{align*}
\min_{c,d,x,z} \quad &\lVert (c,d) - (\tilde{c},\tilde{d}) \rVert_p \\
\text{s.t. }&(x,z) \in D \cap S(c,d), \\
&(c,d) \in C,
\end{align*}$$

where $S(c,d)$ is the optimal solution set of the follower problem and $\lVert \cdot \rVert_p$ is a $p$-norm with $p \in [1, \infty]$. The problem is optimistic: at least one optimal follower solution has to be desired.

Since $x \in S(c,d)$ is implicit, the code replaces it by one of three single-level reformulations, selected with `-p`:

- **KKT** (`bilevel_kkt_nlp`, `bilevel_kkt_milp`, `bilevel_kkt_sos1`): uses the KKT conditions of the follower problem with dual variables $\alpha$ and $\beta$. Complementarity is handled as nonlinear constraints, as SOS1 constraints, or with big-$M$ constraints and binary variables.
- **Strong duality** (`bilevel_sd_nlp`): replaces the complementarity constraints by the single strong-duality constraint.
- **Value function** (`bilevel_value`): replaces $S(c,d)$ by the value function of the follower problem.

`bilevel_kkt_sd` combines the KKT reformulation with the strong-duality constraint.

## Files

| File | Content |
| --- | --- |
| `main.py` | Command line, model setup, solve, solution checks. |
| `graph.py` | `Graph` class: the basic network with commodities as nodes and conversion processes as arcs, plus DIMACS input and output. |
| `probdata.py` | `Probdata` class: the timeexpanded network and the problem data, the `LeaderConstraint`, `FollowerConstraint`, and `Norm` enums, and the DIMACS reader. |
| `generate_primal.py` | Nominal primal model. |
| `generate_dual.py` | Nominal dual model. |
| `generate_primal_dual.py` | Nominal primal-dual model. |
| `generate_bilevel.py` | Bilevel reformulations (KKT, strong duality, value function) and writing of the cost changes. |
| `presolvers.py` | Custom SCIP presolvers. |
| `heuristics.py` | Custom SCIP heuristics. |
| `separators.py` | Custom SCIP separators. |
| `constraints.py` | Constraint handler for the value function reformulation. |
| `check_sol.py` | Checks primal, dual, KKT, and strong-duality feasibility of a solution. |

## Usage

```bash
python main.py -f <file> [-t <timesteps>] [-T <timelimit>] [-p <problem>] [-L <leader>] [-F <follower>] [-n <norm>] [-l <solution>]
```

| Option | Meaning | Default |
| --- | --- | --- |
| `-f`, `--file` | Input file in DIMACS format | required |
| `-t`, `--timesteps` | Number of timesteps | `1` |
| `-T`, `--timelimit` | Time limit in seconds | no limit |
| `-p`, `--problem` | Problem type | `primal` |
| `-L`, `--Leader` | Leader constraint | `alldesign` |
| `-F`, `--Follower` | Follower constraint | `sparsity` |
| `-n`, `--norm` | Norm for the cost change | `linf` |
| `-l`, `--solution` | Initial solution file | none |
| `-u`, `--userplugins` | Custom SCIP plugins; pass `off` to disable | on |

Values for `-p`: `primal`, `dual`, `primaldual`, `bilevel_sd_nlp`, `bilevel_kkt_nlp`, `bilevel_kkt_milp`, `bilevel_kkt_sos1`, `bilevel_value`, `bilevel_kkt_sd`.

Values for `-L`: `debug`, `boiler`, `heatpump`, `storage`, `alldesign`, `allcost`, `electricity`, `gas`, `boilerheatpump`.

Values for `-F`: `boiler`, `heatpump`, `storage`, `sparsity`.

Values for `-n`: `linf`, `l1`, `l2`.

DIMACS input is read as a single timestep, so `-t` does not change the model for this input format. DIMACS network design instances require the follower constraint `-F sparsity`, usually combined with `-L alldesign` or `-L allcost`.

### Example

```bash
python main.py -f instance.dmx -p bilevel_kkt_milp -L alldesign -F sparsity -n l1
```

The instance must be a DIMACS network design instance, i.e. its header line is `p minD <nodes> <arcs> <design_arcs>`. The cost changes are written to `cost_changes.sol`.

### Input format

The only input format is DIMACS network design:

```text
c <comment>
p minD <nodes> <arcs> <design_arcs>
n <node> <supply>
e <design_arc> <capacity> <design_cost>
a <source> <target> <lower_bound> <upper_bound> <cost> <efficiency> <design_arc>
```

- `n` lines give the supply of a node; a negative value is a demand.
- `e` lines define a design variable; the capacity must exceed $10^{15}$.
- `a` lines define an arc; the lower bound is read but ignored.

## License

Licensed under the Apache License, Version 2.0. See [`LICENSE`](LICENSE) for the full text.

Copyright 2025-2026 Jonas Alker, Henri Lefebvre, Marc E. Pfetsch, and Martin Schmidt.

## Authors

- Jonas Alker
- Henri Lefebvre
- Marc E. Pfetsch
- Martin Schmidt
