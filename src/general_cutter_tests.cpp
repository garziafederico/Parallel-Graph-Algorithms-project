/**
 * \file general_cutter_tests.cpp
 * A bunch of test runs that don't test any edge cases, just the general functionality. Some of them are probably outdated.
 *
 */

#include <vector>
#include <iostream>
#include <fstream>

#include <mpi.h>
#include <omp.h>
#include <unistd.h>


#include "cut_graph.h"
#include "Graph.h"
#include "graph_utilities.h"
#include "lib_for_export.h"

void test_parallel_level_computation(int argc, char **argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    if (provided != MPI_THREAD_MULTIPLE) {
        std::cout << "MPI_THREAD_MULTIPLE support is needed" << std::endl;
        exit(1);
    }

    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    Graph g;
    label_t N;

    if (rank == 0) {
        AdjacencyList al = construct_random_adjacency_list(200, 20, 20);
        al.sanity_check();

        N = al.node_offsets.size() - 1;
        MPI_Bcast(&N, 1, label_MPI_t, 0, MPI_COMM_WORLD);

        print_adjacency_list(al);
        g.distributed_initialize(MPI_COMM_WORLD, al);
    } else {
        MPI_Bcast(&N, 1, label_MPI_t, 0, MPI_COMM_WORLD);
        g.distributed_initialize(MPI_COMM_WORLD, {});
    }

    // parallel debugging in clion
    // if (rank == 1) {
    //     int i = 0;
    //     while (!i)
    //         sleep(5);
    // }
    GraphLevelList gll = g.compute_sized_levels(MPI_COMM_WORLD, Global);

    if (rank == 0) {
        std::vector<GraphLevelList> levels(nprocs);

        // copy stuff from rank 0
        levels[0].node_indices = std::move(gll.node_indices);
        levels[0].level_offsets = std::move(gll.level_offsets);
        levels[0].level_sizes = std::move(gll.level_sizes);

        // receive lists
        for (int i = 1; i < nprocs; ++i) {
            label_t n_levels;
            label_t n_nodes;
            // todo maybe there is some MPI function that implements exactly this global collecting
            // todo can probably be merged into one message
            MPI_Recv(&n_levels, 1, label_MPI_t, i, 10, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(&n_nodes, 1, label_MPI_t, i, 11, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

            levels[i].node_indices.resize(n_nodes);
            levels[i].level_offsets.resize(n_levels + 1);
            levels[i].level_sizes.resize(n_levels);

            // todo can probably be merged into one message
            MPI_Recv(levels[i].node_indices.data(), n_nodes, label_MPI_t, i, 12, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);
            MPI_Recv(levels[i].level_offsets.data(), n_levels + 1, label_MPI_t, i, 13, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);
            MPI_Recv(levels[i].level_sizes.data(), n_levels, label_MPI_t, i, 14, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }

        GraphLevelList global_levels = concatenate_graph_level_lists(levels);

        std::cout << std::to_string(global_levels.level_sizes.size()) << " many levels" << std::endl;
        std::cout << std::to_string(global_levels.node_indices.size()) << " many nodes" << std::endl;
        for (int i = 0; i < global_levels.level_offsets.size() - 1; ++i) {
            std::cout << "level: " << std::to_string(i) << std::endl;
            std::cout << "size: " << std::to_string(global_levels.level_sizes[i]) << std::endl;
            std::cout << "nodes: ";
            for (int j = global_levels.level_offsets[i]; j < global_levels.level_offsets[i + 1]; ++j) {
                std::cout << std::to_string(global_levels.node_indices[j]) << " ";
            }
            std::cout << std::endl;
        }
    } else {
        label_t n_levels = gll.level_sizes.size();
        label_t n_nodes = gll.node_indices.size();

        // inverse rebase to make node indices global again
        const label_t inverse_base = (rank * N) / nprocs;
        for (label_t &index: gll.node_indices) {
            index += inverse_base;
        }

        MPI_Send(&n_levels, 1, label_MPI_t, 0, 10, MPI_COMM_WORLD);
        MPI_Send(&n_nodes, 1, label_MPI_t, 0, 11, MPI_COMM_WORLD);

        MPI_Send(&gll.node_indices[0], n_nodes,
                 label_MPI_t, 0, 12, MPI_COMM_WORLD);
        MPI_Send(&gll.level_offsets[0], n_levels + 1, label_MPI_t, 0, 13, MPI_COMM_WORLD);
        MPI_Send(&gll.level_sizes[0], n_levels, label_MPI_t, 0, 14, MPI_COMM_WORLD);
    }
    MPI_Finalize();
}

void test_parallel_io(int argc, char **argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    if (provided != MPI_THREAD_MULTIPLE) {
        std::cout << "MPI_THREAD_MULTIPLE support is needed" << std::endl;
        exit(1);
    }

    if (argc != 3) {
        throw std::invalid_argument("Input and output file must be specified!");
    }

    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    Graph g;
    label_t N;

    if (rank == 0) {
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

        MPI_Bcast(&N, 1, label_MPI_t, 0, MPI_COMM_WORLD);

        print_adjacency_list(al);
        g.distributed_initialize(MPI_COMM_WORLD, al);
    } else {
        MPI_Bcast(&N, 1, label_MPI_t, 0, MPI_COMM_WORLD);
        g.distributed_initialize(MPI_COMM_WORLD, {});
    }

    // parallel debugging in clion
    // if (rank == 1) {
    //     int i = 0;
    //     while (!i)
    //         sleep(5);
    // }
    GraphLevelList gll = g.compute_sized_levels(MPI_COMM_WORLD, Global);

    if (rank == 0) {
        std::vector<GraphLevelList> levels(nprocs);

        // copy stuff from rank 0
        levels[0].node_indices = std::move(gll.node_indices);
        levels[0].level_offsets = std::move(gll.level_offsets);
        levels[0].level_sizes = std::move(gll.level_sizes);

        // receive lists
        for (int i = 1; i < nprocs; ++i) {
            label_t n_levels;
            label_t n_nodes;
            // todo maybe there is some MPI function that implements exactly this global collecting
            // todo can probably be merged into one message
            MPI_Recv(&n_levels, 1, label_MPI_t, i, 10, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(&n_nodes, 1, label_MPI_t, i, 11, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

            levels[i].node_indices.resize(n_nodes);
            levels[i].level_offsets.resize(n_levels + 1);
            levels[i].level_sizes.resize(n_levels);

            // todo can probably be merged into one message
            MPI_Recv(levels[i].node_indices.data(), n_nodes, label_MPI_t, i, 12, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);
            MPI_Recv(levels[i].level_offsets.data(), n_levels + 1, label_MPI_t, i, 13, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);
            MPI_Recv(levels[i].level_sizes.data(), n_levels, label_MPI_t, i, 14, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }

        GraphLevelList global_levels = concatenate_graph_level_lists(levels);
        std::ofstream out(argv[2]);

        std::cout << std::to_string(global_levels.level_sizes.size()) << " many levels" << std::endl;
        std::cout << std::to_string(global_levels.node_indices.size()) << " many nodes" << std::endl;
        for (int i = 0; i < global_levels.level_offsets.size() - 1; ++i) {
            std::cout << "level: " << std::to_string(i) << std::endl;
            std::cout << "size: " << std::to_string(global_levels.level_sizes[i]) << std::endl;
            std::cout << "nodes: ";
            for (int j = global_levels.level_offsets[i]; j < global_levels.level_offsets[i + 1]; ++j) {
                std::cout << std::to_string(global_levels.node_indices[j]) << " ";
                out << std::to_string(global_levels.node_indices[j]) << " ";
            }
            std::cout << std::endl;
            out << std::endl;
        }
    } else {
        label_t n_levels = gll.level_sizes.size();
        label_t n_nodes = gll.node_indices.size();

        // inverse rebase to make node indices global again
        const label_t inverse_base = (rank * N) / nprocs;
        for (label_t &index: gll.node_indices) {
            index += inverse_base;
        }

        MPI_Send(&n_levels, 1, label_MPI_t, 0, 10, MPI_COMM_WORLD);
        MPI_Send(&n_nodes, 1, label_MPI_t, 0, 11, MPI_COMM_WORLD);

        MPI_Send(&gll.node_indices[0], n_nodes,
                 label_MPI_t, 0, 12, MPI_COMM_WORLD);
        MPI_Send(&gll.level_offsets[0], n_levels + 1, label_MPI_t, 0, 13, MPI_COMM_WORLD);
        MPI_Send(&gll.level_sizes[0], n_levels, label_MPI_t, 0, 14, MPI_COMM_WORLD);
    }
    MPI_Finalize();
}

void test_data_distribution(int argc, char **argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    if (provided != MPI_THREAD_MULTIPLE) {
        std::cout << "MPI_THREAD_MULTIPLE support is needed" << std::endl;
        exit(1);
    }

    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    Graph local_graph;
    label_t N;

    if (rank == 0) {
        const AdjacencyList local_adjacency_list = construct_random_adjacency_list(400, 20, 20);

        N = local_adjacency_list.node_offsets.size() - 1;

        std::cout << std::endl << "pre-distributed original: " << std::endl;
        std::cout << "#nodes=" + std::to_string(local_adjacency_list.node_offsets.size() - 1) << std::endl;
        std::cout << "#parents=" + std::to_string(local_adjacency_list.parent_indices.size()) << std::endl;
        std::cout << "offsets: ";
        for (auto &o: local_adjacency_list.node_offsets) {
            std::cout << std::to_string(o) << " ";
        }
        std::cout << std::endl << "parent indices: ";
        for (auto &p: local_adjacency_list.parent_indices) {
            std::cout << std::to_string(p) << " ";
        }
        std::cout << std::endl;


        local_graph.distributed_initialize(MPI_COMM_WORLD, local_adjacency_list);
    } else {
        local_graph.distributed_initialize(MPI_COMM_WORLD, {});
    }

    MPI_Bcast(&N, 1, label_MPI_t, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    for (int r = 0; r < nprocs; ++r) {
        if (r == rank) {
            std::cout << std::endl << "rank " + std::to_string(r) << std::endl;
            std::cout << "#nodes=" + std::to_string(local_graph.getAdjacencyList().node_offsets.size() - 1) <<
                    std::endl;
            std::cout << "#parents=" + std::to_string(local_graph.getAdjacencyList().parent_indices.size()) <<
                    std::endl;
            std::cout << "offsets: ";
            for (auto &o: local_graph.getAdjacencyList().node_offsets) {
                std::cout << std::to_string(o) << " ";
            }

            std::cout << std::endl << "parent indices: ";

            // inverse rebase to make node indices global again
            const label_t inverse_base = (rank * N) / nprocs;
            for (auto &p: local_graph.getAdjacencyList().parent_indices) {
                std::cout << std::to_string(p + inverse_base) << " ";
            }
            std::cout << std::endl;
        }

        MPI_Barrier(MPI_COMM_WORLD);
    }
    MPI_Finalize();
}

void test_linprog(int argc, char **argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    if (provided != MPI_THREAD_MULTIPLE) {
        std::cout << "MPI_THREAD_MULTIPLE support is needed" << std::endl;
        exit(1);
    }

    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    int p = 20000, k = 100, d = 50;
    std::vector<label_t> l(p);
    for (int i = 0; i < p; ++i)
        l[i] = rand() % p / 15;

    const std::vector<label_t> costs(l);
    //linprog_solver_classic(p,k,d,costs);
    std::vector<label_t> solution = linprog_solver_lagrangian(MPI_COMM_WORLD, p, k, d, costs);
    if (rank == 0) {
        std::cout << "found levels: [ ";
        for (int i = 0; i < k; i++) {
            std::cout << solution[i] << ", ";
        }
        std::cout << " ]";
    }


    MPI_Finalize();
}

int main(int argc, char *argv[]) {
    // std::vector<std::vector<int> > dummy_adjacency_list{};
    // Graph dummy_graph(dummy_adjacency_list);
    // dummy_graph.dummy_output(); // to keep compilers from deleting inactive dummy lines
    //
    // highs_test();
    // Graph g = construct_random_graph(400, 20, 20);
    // g.compute_levels();
    // //g.compute_dummy_levels(20);
    // g.plot({1});

    //test_parallel_level_computation(argc, argv);
    //test_parallel_level_computation(argc, argv);
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    if (provided != MPI_THREAD_MULTIPLE) {
        std::cout << "MPI_THREAD_MULTIPLE support is needed";
        exit(1);
    }

    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    AdjacencyList al;
    if (rank == 0) {
        al = construct_random_adjacency_list(200, 20, 20);
        print_adjacency_list(al);
        std::cout << "finished constructing adjacency list";

        // #ifdef BUILD_WITH_PLOTTING
        //         Graph local_g(al);
        //         auto t = local_g.compute_levels(0, al.node_offsets.size() - 1);
        //         local_g.plot({}, t, "pre_distribution_graph.png");
        // #endif
    }
    Graph g;
    g.distributed_initialize(MPI_COMM_WORLD, al);

    // #ifdef BUILD_WITH_PLOTTING
    //     auto a_tmp = g.gather_adjacency_lists(MPI_COMM_WORLD);
    //     if (rank == 0) {
    //         Graph g_tmp(a_tmp);
    //         auto levels_tmp = g_tmp.compute_levels(0, a_tmp.node_offsets.size() - 1);
    //         g_tmp.plot({}, levels_tmp, "regathered_graph.png");
    //     }
    // #endif


    // MPI debugging
    // int i = 0;
    // while (rank == 0 && i == 0) {
    //     sleep(5);
    // }
    const auto [cl, gll] = find_cuts(MPI_COMM_WORLD, g, 5, 5, ThreadLocal);


    if (rank == 0) {
        std::cout << "n_cuts=" << std::to_string(cl.cut_offsets.size() - 1) << std::endl;
        for (int i = 0; i < cl.cut_offsets.size() - 1; i++) {
            std::cout << "cut #" << std::to_string(i) << " = ";
            for (int j = cl.cut_offsets[i]; j < cl.cut_offsets[i + 1]; j++) {
                std::cout << std::to_string(cl.node_indices[j]) << " ";
            }
            std::cout << std::endl;
        }
    }

    const AdjacencyList collected_al = g.gather_adjacency_lists(MPI_COMM_WORLD);

#ifdef BUILD_WITH_PLOTTING
    if (rank == 0) {
        plot_leveled_graph(cl, gll, collected_al, nprocs, "distributed_levelled_graph.png");
    }
#endif

    MPI_Finalize();

    //     std::vector<int> t(5);
    // #pragma omp parallel num_threads(5)
    //     {
    //         const int pid = omp_get_thread_num();
    //         const int target_pid = (pid + 1) % 5;
    //
    // #pragma omp task depend(out:t.data()[target_pid])
    //         t[target_pid] = pid;
    //
    // #pragma omp task depend(in:t.data()[target_pid])
    //         {
    // #pragma omp critical
    //             std::cout << target_pid << t[target_pid] << std::endl;
    //         }
    //     }

    return 0;
}
