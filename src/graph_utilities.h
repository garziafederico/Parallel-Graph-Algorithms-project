/**
 * \file graph_utilities.h
 * See \ref graph_utilities.cpp
 */

#ifndef CUTTER_GRAPH_UTILITIES_H
#define CUTTER_GRAPH_UTILITIES_H
#include "Graph.h"

/**
 * See \file graph_utilities.cpp
 */
AdjacencyList construct_random_adjacency_list(label_t N, label_t I, label_t O);

/**
 * See \file graph_utilities.cpp
 */
void print_adjacency_list(const AdjacencyList &adjacency_list);

/**
 * See \file graph_utilities.cpp
 */
AdjacencyList concatenate_adjacency_lists(const std::vector<AdjacencyList> &lists);

/**
 * See \file graph_utilities.cpp
 */
GraphLevelList concatenate_graph_level_lists(const std::vector<GraphLevelList> &levels);

#ifdef BUILD_WITH_PLOTTING
/**
 * See \file graph_utilities.cpp
 */
void plot_leveled_graph(const CutList &cl, const GraphLevelList &levels, const AdjacencyList &al, int n_procs,
                        std::string filename);
#endif
#endif //CUTTER_GRAPH_UTILITIES_H
