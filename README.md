# [DASFAA 2026]Consensus-on-Graph: Plan-Driven Exploration and Consensus Decision-Making on Knowledge Graphs
Our paper is accepted by DASFAA 2026!
[full paper](https://link.springer.com/chapter/10.1007/978-981-92-0369-7_32)
## Framework

![image](https://github.com/cskyan/CoG/blob/master/photo2-2_00.png)
## 
## Subgraph Construction
***

As show in figure. For each selected relation $r \in R_{topK}$, the framework formulates a batch SPARQL query using the VALUES clause to enable the next exploration stage. For a set of starting entities $E_{i-1} = \{e_1, \dots, e_m\}$, the query to retrieve next-hop entities, with the starting entities as **head entities**, takes the following form:
```sparql
PREFIX ns: <http://rdf.freebase.com/ns/>
SELECT DISTINCT ?startNode ?tailEntity
WHERE {
  VALUES ?startNode {
    ns:e_1 ns:e_2 ... ns:e_m
  }
  ?startNode ns:r ?tailEntity .
}
```
## Experiment
![image](https://github.com/cskyan/CoG/blob/master/performance.png)
![image](https://github.com/cskyan/CoG/blob/master/efficiency.png)

## Knowledge Graph
Before executing CoG, you need to deploy **Freebase** on your local machine. Please follow the [installation instructions](https://github.com/GasolSun36/ToG/tree/main/Freebase).

## Code
Our codes are modified based on the public project [PoG](https://github.com/liyichen-cly/PoG) and [ToG](https://github.com/DataArcTech/ToG). We appreciate the authors for making ToG and PoG open-sourced.
