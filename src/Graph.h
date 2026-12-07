/**
* \file Graph.h
 * See \ref Graph.cpp for details on functions implemented in \ref Graph.cpp.
 */

#ifndef CUTTER_GRAPH_H
#define CUTTER_GRAPH_H
#include <utility>
#include <vector>
#include <mpi.h>
#include "types.h"

class Graph {
public:
    /**
     * See usage instructions in \ref find_cuts.
     */
    explicit Graph() = default;

    /**
     * See usage instructions in \ref find_cuts.
     * this.global_N_ has to be set to the total number of global nodes
     * Todo: needs some global setter or constructor parameter
     * @param al
     */
    explicit Graph(AdjacencyList al) : global_N_(0), adjacency_list_(std::move(al)) {
    }

    /**
     * See \ref Graph.cpp
     */
    [[nodiscard]] GraphLevelList compute_sized_levels(MPI_Comm comm,
                                                      OverarchingEdgesAccuracyLevel overarching_edges_accuracy_level)
    const;

    /**
     * Should be private.
     * See \ref Graph.cpp
     */
    void compute_levels(
        label_t start, label_t end_exclusive,
        std::vector<std::vector<std::vector<label_t> > > &levels_per_thread) const;

    /**
     * Should be private.
     * See \ref Graph.cpp
     */
    void compute_overarching_edges_rank_local(
        MPI_Comm comm,
        const std::vector<std::vector<std::vector<label_t> > > &levels_per_thread,
        std::vector<std::vector<label_t> > &active_edges_per_thread,
        const std::vector<int> &active_edges_task_token,
        std::vector<std::vector<label_t> > &overarching_edges_per_level_per_thread,
        OverarchingEdgesAccuracyLevel overarching_edges_accuracy_level) const;

    /**
     * Should be private.
     * See \ref Graph.cpp
     */
    void compute_overarching_edges_thread_local(
        const std::vector<std::vector<std::vector<label_t> > > &levels_per_thread,
        std::vector<std::vector<label_t> > &overarching_edges_per_level_per_thread) const;

    /**
     * See \ref Graph.cpp
     */
    void dummy_output() const;

#ifdef BUILD_WITH_PLOTTING
    /**
     * See \ref Graph.cpp
     */
    void plot(const std::vector<label_t> &chosen_levels,
              const std::vector<std::vector<label_t> > &nodes_per_level, std::string filename) const;
#endif

    /**
     * See \ref Graph.cpp
     */
    void distributed_initialize(MPI_Comm comm, const AdjacencyList &input_adjacency_list);

    /**
     * See \ref Graph.cpp
     */
    [[nodiscard]] AdjacencyList gather_adjacency_lists(MPI_Comm comm) const;

    /**
     * Only intended for testing.
     * @return this.adjacency_list_
     */
    [[nodiscard]] const AdjacencyList &getAdjacencyList() const {
        return adjacency_list_;
    }

    /**
     * Used in \ref find_cuts in rebasing node labels.
     * @return this.global_N_
     */
    [[nodiscard]] label_t get_global_N() const {
        return global_N_;
    }

    // block copying, should be safe to remove now that we know a bit more about C++ copying vs. moving
    Graph(const Graph &) = delete;

    void operator=(const Graph &) = delete;

    // allow moving
    Graph(Graph &&) = default;

    Graph &operator=(Graph &&) = default;

private:
    /**
     * Total number of nodes. Needed by \ref find_cuts for rebasing node labels.
     */
    label_t global_N_{};

    /**
     * The adjacency list of the (local) graph this graph instance works on.
     */
    AdjacencyList adjacency_list_;
};


#endif //CUTTER_GRAPH_H
