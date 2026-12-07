/**
 * \file lib_for_export.cpp
 * Contains \ref find_cuts that is the core of the library interface. Besides this, the library interface is supposed to
 * include \ref Graph, \ref AdjacencyList, \ref CutList and maybe some utility functions.
 *
 * Todo: do the library interface properly via cmake.
 */

// calling side:
// somehow setup AdjacencyList on rank 0
// default-construct graphs
// call graph.distributed_initialize(...) on every rank
//

#include <lib_for_export.h>
#include "cut_graph.h"
#include "Graph.h"
#include "graph_utilities.h"
#include <ranges>
#include <algorithm>
#include <iostream>

/**
 * Central library interface function that takes a distributed graph, other parameters and computes minimal cuts.
 * @param comm MPI communicator.
 * @param g Local graph of the MPI rank.
 * @param n_cuts Number of wanted cuts.
 * @param min_distance Minimal distance between the cuts in terms of number of graph levels.
 * @param overarching_edges_accuracy_level See \ref OverarchingEdgesAccuracyLevel.
 * @return Cut list and graph level list on rank 0, other ranks get empty default values.
 *
 * The intended usage when using the built-in data distribution:
 * 1. Set up an \ref AdjacencyList instance on rank 0.
 * 2. Set up graph instances with the default constructor.
 * 3. Call \ref Graph::distributed_initialize on each MPI rank.
 * 4. Call \ref find_cuts on each rank.
 *
 * The intended usage when you distribute data on your own:
 * 1. Somehow get an \ref AdjacencyList instance on each MPI rank
 * 2. Construct a \ref Graph instance on each MPI rank with the suiting constructor.
 * 3. Set graph.global_N_ on each graph to the total number of global nodes (needed in \ref find_cuts for rebasing labels)
 * Todo: setting global_N_ needs some public setter or function parameter, this feels very unclean in general, maybe find some other way
 * 4. Call \ref find_cuts on each rank.
 */
std::pair<CutList, GraphLevelList> find_cuts(const MPI_Comm comm, const Graph &g, const label_t n_cuts,
                                             const label_t min_distance,
                                             OverarchingEdgesAccuracyLevel overarching_edges_accuracy_level) {
    int rank, nprocs;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &nprocs);

    // compute levels and calculate their sizes
    const label_t global_N = g.get_global_N();
    GraphLevelList local_levels = g.compute_sized_levels(comm, overarching_edges_accuracy_level);
    GraphLevelList global_levels;

    // collect levels on rank 0
    if (rank == 0) {
        std::vector<GraphLevelList> levels(nprocs);

        // copy stuff from rank 0
        levels[0].node_indices = std::move(local_levels.node_indices);
        levels[0].level_offsets = std::move(local_levels.level_offsets);
        levels[0].level_sizes = std::move(local_levels.level_sizes);

        // receive lists
        for (int i = 1; i < nprocs; ++i) {
            label_t n_levels;
            label_t n_nodes;
            // todo maybe there is some MPI function that implements exactly this global collecting
            // todo can probably be merged into one message
            MPI_Recv(&n_levels, 1, label_MPI_t, i, 10, comm, MPI_STATUS_IGNORE);
            MPI_Recv(&n_nodes, 1, label_MPI_t, i, 11, comm, MPI_STATUS_IGNORE);

            levels[i].node_indices.resize(n_nodes);
            levels[i].level_offsets.resize(n_levels + 1);
            levels[i].level_sizes.resize(n_levels);

            // todo can probably be merged into one message
            MPI_Recv(levels[i].node_indices.data(), n_nodes, label_MPI_t, i, 12, comm,
                     MPI_STATUS_IGNORE);
            MPI_Recv(levels[i].level_offsets.data(), n_levels + 1, label_MPI_t, i, 13, comm,
                     MPI_STATUS_IGNORE);
            MPI_Recv(levels[i].level_sizes.data(), n_levels, label_MPI_t, i, 14, comm, MPI_STATUS_IGNORE);
        }

        global_levels = concatenate_graph_level_lists(levels);
    } else {
        label_t n_levels = local_levels.level_sizes.size();
        label_t n_nodes = local_levels.node_indices.size();

        // inverse rebase to make node indices global again
        const label_t inverse_base = (rank * global_N) / nprocs;
        for (label_t &index: local_levels.node_indices) {
            index += inverse_base;
        }

        MPI_Send(&n_levels, 1, label_MPI_t, 0, 10, comm);
        MPI_Send(&n_nodes, 1, label_MPI_t, 0, 11, comm);

        MPI_Send(local_levels.node_indices.data(), n_nodes,
                 label_MPI_t, 0, 12, comm);
        MPI_Send(local_levels.level_offsets.data(), n_levels + 1, label_MPI_t, 0, 13, comm);
        MPI_Send(local_levels.level_sizes.data(), n_levels, label_MPI_t, 0, 14, comm);
    }

    // AdjacencyList gathered_al = g.gather_adjacency_lists(comm);
    // if (rank == 0) {
    //     CutList empty_cl;
    //     plot_leveled_graph(empty_cl, global_levels, gathered_al, nprocs, "levelled_graph_pre_cutting.png");
    // }

    // if (rank == 0) {
    //     label_t size_sum = 0;
    //     for (int i = 0; i < global_levels.level_sizes.size(); ++i) {
    //         size_sum += global_levels.level_sizes[i];
    //         std::cout << "level " << std::to_string(i) << ": size " << std::to_string(global_levels.level_sizes[i]) <<
    //                 std::endl;
    //     }
    //     std::cout << "total level size sum: " << std::to_string(size_sum) << std::endl;
    // }

    /**
     * broadcast global levels to every rank
     * HiGHS only supports shared-memory parallelism. You can work around this by partitioning
     * the linear program and then solve these smaller subproblems on each compute-node, but
     * the linear program partitioning would have taken too long to implement. So instead an easier
     * approach to parallize it across compute-nodes a little bit is implemented and then each
     * node runs HiGHS which can use the on-node cores.
     * adapting this to the proper partitioning is one of the main todos
     */
    // broadcast level offsets
    label_t n_level_offsets;
    if (rank == 0) {
        n_level_offsets = global_levels.level_offsets.size();
    }
    MPI_Bcast(&n_level_offsets, 1, label_MPI_t, 0, comm);

    if (rank != 0) {
        global_levels.level_offsets.resize(n_level_offsets);
    }
    MPI_Bcast(&global_levels.level_offsets[0], n_level_offsets, label_MPI_t, 0, comm);

    // calculate number of nodes and levels from level offsets, resize on ranks != 0
    label_t n_node_indices = global_levels.level_offsets.back();
    label_t n_levels = global_levels.level_offsets.size() - 1;

    if (rank != 0) {
        global_levels.node_indices.resize(n_node_indices);
        global_levels.level_sizes.resize(n_levels);
    }

    // actually broadcast node indices and level sizes
    MPI_Bcast(&global_levels.node_indices[0], n_node_indices, label_MPI_t, 0, comm);
    MPI_Bcast(&global_levels.level_sizes[0], n_levels, label_MPI_t, 0, comm);

    // run linear program
    const label_t p = global_levels.level_sizes.size();
    const label_t k = n_cuts;
    const label_t d = min_distance;

    if (d > p) {
        throw std::runtime_error("min_distance must be smaller than number of levels");
    }

    // list of indices of labels that are cuts
    const std::vector<label_t> cuts = linprog_solver_lagrangian(comm, p, k, d, global_levels.level_sizes);

    if (rank == 0) {
        std::cout << cuts.size() << " cuts" << std::endl;
    }
    // turn list of cut indices into CSR-like structure of cut nodes
    CutList cl;
    cl.cut_offsets.resize(cuts.size() + 1);
    for (int i = 0; i < cuts.size(); ++i) {
        cl.cut_offsets[i] = cl.node_indices.size();

        const label_t start_node_index = global_levels.level_offsets[cuts[i]];
        const label_t end_node_index = global_levels.level_offsets[cuts[i] + 1];
        auto sub = std::ranges::subrange(global_levels.node_indices.begin() + start_node_index,
                                         global_levels.node_indices.begin() + end_node_index);
        std::ranges::copy(sub, std::back_inserter(cl.node_indices));
    }
    cl.cut_offsets.back() = cl.node_indices.size();

    return std::make_pair(cl, global_levels);
}
