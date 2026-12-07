/**
 * \file lib_for_export.h
 * See \ref lib_for_export.cpp
 */

#ifndef CUTTER_LIB_FOR_EXPORT_H
#define CUTTER_LIB_FOR_EXPORT_H
#include "Graph.h"
#include "types.h"

// todo also export AdjacencyList, Graph and CutList this can be done with cmake I think

/**
 * See \ref lib_for_export.cpp
 */
std::pair<CutList, GraphLevelList> find_cuts(MPI_Comm comm, const Graph &g, label_t n_cuts, label_t min_distance,
                                             OverarchingEdgesAccuracyLevel overarching_edges_accuracy_level);

#endif //CUTTER_LIB_FOR_EXPORT_H
