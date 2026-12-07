/**
 * \file cut_graph.h
 * See \ref cut_graph.cpp
 */

#ifndef CUTTER_CUT_GRAPH_H
#define CUTTER_CUT_GRAPH_H
#include <vector>
#include <mpi.h>
#include <types.h>

enum Command {
    CMD_EVAL_LAMBDA,
    CMD_TERMINATE
};

/**
* See usage instructions in \ref cut_graph.cpp
*/
void linprog_solver_classic(int p, int k, int d, std::vector<double> l);
/**
* See usage instructions in \ref cut_graph.cpp
*/
std::vector<label_t> linprog_solver_lagrangian(MPI_Comm comm, int p, int k, int d, const std::vector<label_t>& level_sizes );


#endif //CUTTER_CUT_GRAPH_H
