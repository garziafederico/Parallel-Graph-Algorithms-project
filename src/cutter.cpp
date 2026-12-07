/**
 * \file cutter.cpp
 * The main interface binary of this project. Takes the input graph file, number of cuts, minimal distances between cuts,
 * overarching edges computation accuracy and calculates the minimal cuts.
 *
 * Currently only supports single-threaded file-io. If this is a bottleneck, consider using the library interface with your own data distribution.
 */

#include <vector>
#include <iostream>
#include <fstream>

#include <mpi.h>
#include <omp.h>
#include <unistd.h>
#include <chrono>

#include "cut_graph.h"
#include "Graph.h"
#include "graph_utilities.h"
#include "lib_for_export.h"

/**
 * The same like in \ref create_graphs.cpp
 * Todo: move this into some kind of utility functions file to avoid code duplication.
 * @param argv
 * @param arg_index
 * @return
 */
int parse_integer_arg(char *argv[], int arg_index) {
    try {
        std::string arg = argv[arg_index]; // get the first command line argument
        size_t pos; // for checking extra characters
        int value = std::stoi(arg, &pos); // convert string to int

        // Check if there were extra characters after the number
        if (pos != arg.size()) {
            throw std::invalid_argument("Extra characters after number");
        }

        return value;
    } catch (const std::invalid_argument &e) {
        std::cerr << "Error: argument is not a valid integer\n";
        return 1;
    } catch (const std::out_of_range &e) {
        std::cerr << "Error: integer out of range\n";
        return 1;
    }
}

/**
 * See \ref cutter.cpp
 * @param argc
 * @param argv Has to contain input file path, output file path, number of cuts, minimial distance between cuts and overarching edges calculation accuracy.
 * @return List of cuts in output file.
 *
 * Needs MPI_THREAD_MULTIPLE.
 * Todo: if OMP_NUM_THREADS=1, MPI_THREAD_MULTIPLE isn't needed anymore, add this to the code
 */
int main(int argc, char *argv[]) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    if (provided != MPI_THREAD_MULTIPLE) {
        std::cout << "MPI_THREAD_MULTIPLE support is needed" << std::endl;
        exit(1);
    }

    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);


    // debugging
#pragma omp parallel
    {
        int pid = omp_get_thread_num();
        int num_threads = omp_get_num_threads();
        int cpu = sched_getcpu();

#pragma omp critical
        {
            std::cout << "Rank " << rank << "/" << nprocs
                    << " Thread " << pid << "/" << num_threads
                    << " CPU " << cpu
                    << " PID " << getpid() << std::endl;
            std::cout.flush();
        }
    }

    if (argc != 6) {
        throw std::invalid_argument(
            "needs args for input file, output file, num cuts, min_distance and overarching edges accuracy level");
    }

    // parse command line arguments
    int n_cuts = parse_integer_arg(argv, 3);
    int min_distance = parse_integer_arg(argv, 4);
    std::string accuracy_level = argv[5];
    OverarchingEdgesAccuracyLevel overarching_edges_accuracy_level;
    if (accuracy_level == "edges-global") {
        overarching_edges_accuracy_level = Global;
    } else if (accuracy_level == "edges-ranklocal") {
        overarching_edges_accuracy_level = ProcessLocal;
    } else if (accuracy_level == "edges-threadlocal") {
        overarching_edges_accuracy_level = ThreadLocal;
    } else {
        throw std::invalid_argument(
            "Unknown accuracy level. Must be one of [edges-global, edges-ranklocal, edges-threadlocal]");
    }

    // runtime measurement
    auto start_time = std::chrono::high_resolution_clock::now();

    Graph g;

    // read file on rank 0 and do distributed initialization
    if (rank == 0) {
        label_t N;
        AdjacencyList al;
        std::ifstream in(argv[1]);
        if (!(in >> N)) {
            throw std::invalid_argument("The first line of the input file must contain the number of nodes!");
        }
        al.node_offsets.reserve(N + 1);
        label_t parent, node, last_node = -1;
        while (in >> node >> parent) {
            for (label_t i = 0; i < node - last_node; ++i) {
                al.addNode();
            }
            al.parent_indices.push_back(parent);
            last_node = node;
        }
        al.addNode();

        al.sanity_check();

        //print_adjacency_list(al);

        // exclude file io from runtime
        start_time = std::chrono::high_resolution_clock::now();

        g.distributed_initialize(MPI_COMM_WORLD, al);
    } else {
        g.distributed_initialize(MPI_COMM_WORLD, {});
    }

    // compute cuts
    const auto [cl, _] = find_cuts(MPI_COMM_WORLD, g, n_cuts, min_distance, overarching_edges_accuracy_level);

    // file output and runtime on rank 0
    if (rank == 0) {
        auto end_time = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed_seconds = end_time - start_time;
        std::cout << "Elapsed time: " << elapsed_seconds.count() << " seconds" << std::endl;

        std::ofstream out(argv[2]);

        for (int i = 0; i < cl.cut_offsets.size() - 1; ++i) {
            for (int j = cl.cut_offsets[i]; j < cl.cut_offsets[i + 1]; ++j) {
                out << std::to_string(cl.node_indices[j]) << " ";
            }
            out << std::endl;
        }

        out.flush();
    }

    MPI_Finalize();
    return 0;
}
