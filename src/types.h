#ifndef CUTTER_TYPES_H
#define CUTTER_TYPES_H

#include <mpi.h>
#include <vector>
#include <stdexcept>
#include <string>

/**
 * Placeholder for the label type. We didn't want to decide on a limit on the number of nodes so we didn't commit to a type.
 * It has to be signed! Rebasing when using MPI partitions makes node indices from earlier partitions negative
 * (i.e. the first local node is label 0 and nodes that appear earlier in the global list (and occur in the predecessor lists)
 * have then a negative label) which implicitly stores which edges go outside the current partition.
 */
#define label_t int

/**
 * MPI type representation of label_t.
 */
#define label_MPI_t MPI_INT
static_assert(std::is_signed_v<label_t>,
              "label_t must be a signed type");

/**
 * Very long edges can reach across entire rank or thread partitions without their sink or source in the respective partitions.
 * This needs linear communication pipelines, therefore you have to choose a trade-off between accuracy and parallelism.
 * This can't be perfectly parallelized, see report for explanation.
 */
enum OverarchingEdgesAccuracyLevel {
    /**
     * Computes exact numbers of overarching edges but has the pipeline dependencies from ::ProcessLocal and creates
     * a linear pipeline from last rank to first rank. Information has to travel thread by thread from last thread of
     * last rank to first thread of first rank
     */
    Global,

    /**
     * Computes overarching edges per rank, meaning MPI processes run separately and don't communicate, but creates
     * a linear communication pipeline from respective last thread to respective first thread.
     */
    ProcessLocal,

    /**
     * Computes overarching edges per thread, meaning no communication between any partition, neither MPI nor OpenMP.
     * Enables good parallelism but loses lots of overarching edges depending on thread partition sizes. Depending on
     * the amount and length of overarching edges, this produces useless results because can overarching edges can
     * dominate the level sizes.
     */
    ThreadLocal
};

// basically a CRS-like storage format for adjacency lists
// needed for usable MPI communication performance
// it is also crucial for at least computing overarching edges that nodes are (implicitly) ordered by label
//

/**
 * An optimized storage format for adjacency lists that mimics the compressed row storage format for sparse matrices
 * including a sentinel entry in the pointer list.
 * The contiguous memory enables good MPI communication performance and should help with caching.
 * Additionally, this implicitly forces nodes to be ordered by label which is required by several parts in the
 * level computation.
 * Todo: This storage pattern is reused several times. Turning it into an abstract class with subclasses might be worthwhile.
 * See \ref GraphLevelList and \ref CutList.
 *
 * AdjacencyList represents an adjacency list of the form l = [p_0, p_1, ...] where p_i contains the predecessors of node i.
 *
 * Creating this after the graph creation on the caller side can probably only be done serially, so it's preferred to
 * already create this structure from the beginning on the caller side. This is also the reason why there are no constructors yet
 * that take a list of lists storage format.
 */
struct AdjacencyList {
    /**
     * List of all predecessors, i.e. all sources of edges.
     */
    std::vector<label_t> parent_indices;

    /**
     * Pointers into \ref parent_indices that indicate where the predecessors of a node start.
     * Has to contain a sentinel entry at the end, i.e. node_offsets.back() == parent_indices.size()
     */
    std::vector<label_t> node_offsets;

    AdjacencyList() = default;

    void addNodes(const label_t amount) {
        const size_t index = parent_indices.size();
        for (int i = 0; i < amount; ++i) {
            node_offsets.push_back(index);
        }
    }

    void addNode() {
        addNodes(1);
    }

    /**
     * Checks:
     * * first node_offsets entry must be 0
     * * if node_offsets only contains the sentinel, then parent_indices has to be empty
     * * node_offsets values must not decrease
     * * predecessor labels have to be from earlier nodes
     */
    void sanity_check() const {
        if (!node_offsets.empty() && node_offsets[0] != 0) {
            throw std::runtime_error(
                "first node offset must be zero, instead found value " + std::to_string(node_offsets[0]));
        }

        if (node_offsets.size() < 2) {
            if (!parent_indices.empty()) {
                throw std::runtime_error(
                    "empty adjacency list that only includes a sentinel must not include any parent indices");
            }
            return;
        }

        for (label_t i = 0; i < node_offsets.size() - 1; i++) {
            if (node_offsets[i] > node_offsets[i + 1]) {
                throw std::runtime_error(
                    "node offsets must not decrease, found offset[" + std::to_string(i) + "]=" +
                    std::to_string(node_offsets[i]) + " and offset[" + std::to_string(i + 1) + "]=" + std::to_string(
                        node_offsets[i + 1]));
            }
        }

        for (label_t i = 0; i < node_offsets.size() - 1; i++) {
            for (label_t j = node_offsets[i]; j < node_offsets[i + 1]; j++) {
                if (parent_indices[j] >= i) {
                    throw std::runtime_error(
                        "parent indices can only belong to earlier nodes, found parent " + std::to_string(
                            parent_indices[j]) +
                        " in node " + std::to_string(i));
                }
            }
        }
    }

    // maybe add a static function like construct_SERIALLY_from_adjacency_vector instead of the helper constructor to make it really fcking clear
};

/**
 * See \ref AdjacencyList. GraphLevelList has the same patterns, it only stores other kinds of data.
 */
struct GraphLevelList {
    /**
     * CRS-like data array.
     * Todo: is node_indices ever something else than node_indices[i] == i for all i?
     */
    std::vector<label_t> node_indices;

    /**
     * CRS-like pointer array.
     * Last element has to be a sentinel.
     */
    std::vector<label_t> level_offsets;

    /**
     * List of level sizes. Doesn't belong to the CRS format but fits into the structure.
     */
    std::vector<label_t> level_sizes;

    GraphLevelList() = default;
};

/**
 * MPI context that stores frequently used MPI values, namely the communicator, current rank and the number of processes. Currently unused.
 */
struct MPIContext {
    MPI_Comm comm;
    int rank;
    int n_procs;

    MPIContext(MPI_Comm c) : comm(c), rank(-1), n_procs(-1) {
        MPI_Comm_rank(comm, &rank);
        MPI_Comm_size(comm, &n_procs);
    }
};

/**
 * See \ref AdjacencyList. CutList has the same patterns, it only stores other kinds of data.
 */
struct CutList {
    /**
     * CRS-like data array.
     */
    std::vector<label_t> node_indices;

    /**
     * CRS-like pointer array.
     * Last element has to be a sentinel.
     */
    std::vector<label_t> cut_offsets;
};

#endif //CUTTER_TYPES_H
