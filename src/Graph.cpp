//
// Created by uni on 1/7/26.
//


#include "Graph.h"
#include <iostream>
#include <algorithm>
#include <cmath>
#include <mpi.h>
#include <omp.h>
#include <cassert>

#include "graph_utilities.h"

#ifdef BUILD_WITH_PLOTTING
#include <SFML/Graphics.hpp>
#endif

/**
 * Levels the graph and computes level sizes.
 * @param comm MPI communicator
 * @param overarching_edges_accuracy_level See \ref OverarchingEdgesAccuracyLevel
 * @return sized graph levels
 *
 * Todo: implement level merging around partition borders. Partitioning separates exact levels in most cases
 *  which inflates level sizes. Should be an easy communicate level in one direction and catch edge case if actually no
 *  levels were split. More details in the report.
 */
GraphLevelList Graph::compute_sized_levels(MPI_Comm comm,
                                           OverarchingEdgesAccuracyLevel overarching_edges_accuracy_level) const {
    // needed for OpenMP communication in overarching edges computation
    std::vector<GraphLevelList> local_levels{};
    std::vector<std::vector<std::vector<label_t> > > levels_per_thread;
    std::vector<std::vector<label_t> > active_edges_per_thread;
    // for omp task dependency ids, must not ever be edited, moved etc. while overarching edges computation is running
    std::vector<int> active_edges_task_token;
    // output for computing the overarching edges
    std::vector<std::vector<label_t> > overarching_edges_per_level_per_thread;

#pragma omp parallel
    {
        const int n_threads = omp_get_num_threads();

#pragma omp single
        {
            local_levels.resize(n_threads);
            levels_per_thread.resize(n_threads);
            active_edges_per_thread.resize(n_threads + 1);
            active_edges_task_token.resize(n_threads + 1);
            overarching_edges_per_level_per_thread.resize(n_threads);
        }

        const int pid = omp_get_thread_num();

        const label_t N = adjacency_list_.node_offsets.size() - 1;
        const label_t start = pid * N / n_threads;
        const label_t end = (pid + 1) * N / n_threads;

        compute_levels(start, end, levels_per_thread);
        std::vector<std::vector<label_t> > &nodes_per_level = levels_per_thread[pid];

        //merge_border_levels(nodes_per_level);

        // std::vector<...> nodes_per_level;
        // #pragma omp task depend(out: token[tid] ...
        //      nodes_per_level = compute_levels(...)
        // edge handling ...
        // #pragma omp task depend(in: token[tid - 1] ...
        //      merge_border_levels
        // if partition only has one level there might be race conditions on it (writes from one side, reads from other side)
        // needs global nodes_per_level_per_thread for communication

        // compute level sizes
        if (overarching_edges_accuracy_level == ThreadLocal) {
            compute_overarching_edges_thread_local(
                levels_per_thread,
                overarching_edges_per_level_per_thread);
        } else {
            // active_edges_task_token must not ever change during compute_overarching_edges call
            compute_overarching_edges_rank_local(comm,
                                                 levels_per_thread, active_edges_per_thread, active_edges_task_token,
                                                 overarching_edges_per_level_per_thread,
                                                 overarching_edges_accuracy_level);
        }


        std::vector<label_t> level_sizes(nodes_per_level.size());
        for (int i = 0; i < nodes_per_level.size(); ++i) {
            level_sizes[i] = nodes_per_level[i].size() + overarching_edges_per_level_per_thread[pid][i];
        }

        // convert results into GraphLevelList instance
        local_levels[pid].level_sizes = level_sizes;
        local_levels[pid].level_offsets.resize(nodes_per_level.size() + 1);
        for (int i = 0; i < nodes_per_level.size(); ++i) {
            local_levels[pid].level_offsets[i] = local_levels[pid].node_indices.size();
            local_levels[pid].node_indices.insert(local_levels[pid].node_indices.end(), nodes_per_level[i].begin(),
                                                  nodes_per_level[i].end());
        }
        // add sentinel
        local_levels[pid].level_offsets[nodes_per_level.size()] = local_levels[pid].node_indices.size();
    }

    // node indices MPI-rank-local so they don't need any rebasing between OpenMP threads
    GraphLevelList node_level_list = concatenate_graph_level_lists(local_levels);

    return node_level_list;
}

/**
 * The actual leveling of the graph. Doing it purely locally on MPI ranks doesn't hurt the leveling accuracy too much.
 * Especially when avoiding gaps. See the report for more details.
 * @param start Label of the first node to consider, inclusive.
 * @param end_exclusive Label of the last node to 'consider', exclusive.
 * @param levels_per_thread Output vector.
 *
 * Avoids any label gaps currently.
 */
void Graph::compute_levels(const label_t start, const label_t end_exclusive,
                           std::vector<std::vector<std::vector<label_t> > > &levels_per_thread) const {
    int pid = omp_get_thread_num();

    // todo these should be asserts
    if (start < 0) {
        throw std::invalid_argument("start must be >= 0");
    }
    if (end_exclusive > adjacency_list_.node_offsets.size() - 1) {
        throw std::invalid_argument("end_exclusive must be <= node_offsets.size() - 1");
    }
    std::vector<label_t> level_of_node(adjacency_list_.node_offsets.size());
    std::vector<std::vector<label_t> > &nodes_per_level = levels_per_thread[pid];

    if (adjacency_list_.node_offsets.size() > 1) {
        nodes_per_level.push_back(std::vector<label_t>());
    }

    for (int i = start; i < end_exclusive; ++i) {
        // todo: this comment is outdated, because label_t is limited to signed types so the mentioned fix is viable
        // this value is wrong if there are no valid parents, but setting an invalid value would need negative numbers
        // and this would limit label_t to signed types
        // parent_with_highest_index is only used if num_of_parents > 0, so only when it has a valid value
        label_t highest_parent_level = 0;
        label_t num_of_parents = 0;

        for (int j = adjacency_list_.node_offsets[i]; j < adjacency_list_.node_offsets[i + 1];
             ++j) {
            const label_t parent_index = adjacency_list_.parent_indices[j];

            // ignore parents outside the [start, end) range
            // this shouldn't be too bad for leveling accuracy, see the final paper for an explanation
            if (parent_index < start) {
                continue;
            }

            num_of_parents++;
            const label_t parent_level = level_of_node[parent_index];
            if (highest_parent_level < parent_level + 1) {
                highest_parent_level = parent_level + 1;
            }
        }

        if (i > 0 && num_of_parents > 0) {
            // middle node with parents in the current partition -> standard case
            const label_t m = highest_parent_level;
            const label_t level_of_previous_node = level_of_node[i - 1];

            // todo distance is a bad name, a distance can't be negative, but here the sign is very important
            const label_t distance = level_of_previous_node - m;
            if (distance > 0) {
                // todo here is the weird gap stuff that nobody understands anymore
                //  allowing gaps would be added here
                // int gap_size = 0;
                // for (int j = 0; j < adjacency_list_.size(); ++j) {
                //     if (distance > 0) {
                //         // The condition doesn't depend on j
                //         gap_size = i - j - 1;
                //         break;
                //     }
                // }
                // label_t num_of_added_edges = num_of_parents * distance;
                // if (num_of_added_edges > gap_size) {
                //     // The same code in both cases?
                //     current_node->setLevel(previous_node->getLevel());
                //     levels_[previous_node->getLevel()].addNode(current_node->getLabel());
                // } else {
                //     current_node->setLevel(previous_node->getLevel());
                //     levels_[previous_node->getLevel()].addNode(current_node->getLabel());
                // }
                level_of_node[i] = level_of_previous_node;
                nodes_per_level[level_of_previous_node].push_back(i);
            } else {
                for (int j = nodes_per_level.size(); j <= m; ++j) {
                    nodes_per_level.push_back(std::vector<label_t>());
                }
                level_of_node[i] = m;
                nodes_per_level[m].push_back(i);
            }
        } else if (i > 0) {
            // middle node with all of its parents in previous partitions -> put in the level of the previous node
            const label_t level_of_previous_node = level_of_node[i - 1];
            level_of_node[i] = level_of_previous_node;
            nodes_per_level[level_of_previous_node].push_back(i);
        } else {
            // put first node in level 0
            level_of_node[i] = 0;
            nodes_per_level[0].push_back(i);
        }
    }

    for (const auto &level: nodes_per_level) {
        for (const auto node: level) {
            assert(
                node >= 0 &&
                "level must only contain nodes from the current partition, found a negative index instead");
        }
    }
}

/**
 * Currently broken. Computes the overarching edges with global or process-local accuracy. For a description of the
 * algorithm, see the report.
 *
 * @param comm MPI communicator.
 * @param levels_per_thread Input vector containing the leveling computed in \ref compute_levels.
 * @param active_edges_per_thread OpenMP communication vector, see description below.
 * @param active_edges_task_token Vector of tokens for OpenMP task dependencies, must not ever be edited, moved, during this function call.
 * @param overarching_edges_per_level_per_thread Output vector for level sizes.
 * @param overarching_edges_accuracy_level See \ref OverarchingEdgesAccuracyLevel
 *
 * About \ref active_edges_per_thread: Imagine it like l_0 t_0 l_1 t_1 ... l_n t_n l_(n+1) where l_i means list i and t_i means thread i.
 * Each l_i contains the edges that started in t_i or some earlier partition and don't have their sources in ti. In other words
 * the edges that reach into t_(i-1). That means that open edges from another MPI partition are put into l_(n+1). Each thread t_i
 * reads from l_(i+1) and writes to l_i. The edges in l_0 are sent to another MPI partition.
 *
 * Uses shared global vectors for OpenMP communication and OpenMP tasks for the ordering of the linear communication pipeline.
 * Probably something about the OpenMP communication is still broken. At least one of the asserts that checks some basic
 * aspect on the distribution of the nodes fails, so either something about the labels or about the distribution of the nodes is broken.
 *
 * An easier implementation would be to just compute overarching edges serially. That wouldn't change too much about the runtime.
 * See the report for details.
 */
void Graph::compute_overarching_edges_rank_local(
    MPI_Comm comm,
    const std::vector<std::vector<std::vector<label_t> > > &levels_per_thread,
    std::vector<std::vector<label_t> > &active_edges_per_thread,
    // because of omp stuff apparently the token vector has to be mutable
    const std::vector<int> &active_edges_task_token,
    // the output parameter
    std::vector<std::vector<label_t> > &overarching_edges_per_level_per_thread,
    OverarchingEdgesAccuracyLevel overarching_edges_accuracy_level) const {
    // thread-local accuracy is done in a separate function
    assert(overarching_edges_accuracy_level == Global || overarching_edges_accuracy_level == ProcessLocal);

    const int n_threads = omp_get_num_threads();

    int rank, n_procs;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &n_procs);

    // adds edges that start in this partition but end in another to the communication vector for open edges
    const auto add_new_open_edges = [&](const int pid) {
        const label_t N = adjacency_list_.node_offsets.size() - 1;
        const label_t start = pid * N / n_threads;
        const label_t end_exclusive = (pid + 1) * N / n_threads;

        // TODO these loops are very hard to unroll, maybe use some sorted structure to avoid the if-blocks
        for (int i = start; i < end_exclusive; ++i) {
            for (int j = adjacency_list_.node_offsets[i]; j < adjacency_list_.node_offsets[i + 1]; ++j) {
                const label_t parent = adjacency_list_.parent_indices[j];
                if (parent < start) {
                    active_edges_per_thread[pid].push_back(parent);
                }
            }
        }
    };

    // computes the overarching edges in this partition
    const auto compute_overarching_edges_for_partition = [&](int pid, const label_t initially_active_edges,
                                                             std::vector<label_t> &starts,
                                                             const std::vector<std::vector<label_t> > &
                                                             nodes_per_level) {
        // starts has to fit in all parent indices or segfaults will occur
        // TODO each thread only handles a subset of nodes -> the rest of starts is unused -> optimize this and set the actually needed size in the beginning

        overarching_edges_per_level_per_thread[pid].resize(nodes_per_level.size());

        label_t currently_active_edges = initially_active_edges;

        for (label_t i = static_cast<label_t>(nodes_per_level.size()) - 1; i >= 0; --i) {
            for (const label_t n: nodes_per_level[i]) {
                assert(
                    n < starts.size() &&
                    "levels must not contain nodes whose index is outside the local adjacency list's size, i.e. that come from a partition to the right");

                currently_active_edges -= starts[n];

                // this line should be useless, each node belongs to exactly one level
                starts[n] = 0;
            }

            overarching_edges_per_level_per_thread[pid][i] = currently_active_edges;

            for (const label_t n: nodes_per_level[i]) {
                for (int j = adjacency_list_.node_offsets[n]; j < adjacency_list_.node_offsets[n + 1]; ++j) {
                    const label_t parent = adjacency_list_.parent_indices[j];

                    for (const label_t &node: nodes_per_level[i]) {
                        if (node == parent) {
                            std::cout << "source and sink of an edge occur in the same level" << std::endl;
                            break;
                        }
                    }

                    currently_active_edges++;
                    // negative parent indices mean that the parents got distributed to an earlier partition
                    // do not add negative indices to starts[0], this causes problems on rank 0 when the algorithm does
                    // active edges -= rank[0] because then all those edges that end in an earlier partition get subtracted
                    // even though they are still open
                    if (parent >= 0) {
                        starts[parent]++;
                    }
                }
            }
        }
    };

    // task creation has to be done serially to ensure that all in dependencies exist at task creation
    // otherwise they are automatically satisfied
    // only the task creation is serial, the execution is in parallel
#pragma omp single
    {
        // wait for open edges from right MPI partition ------------------------------------------------------
        int pid = omp_get_thread_num();
        if (overarching_edges_accuracy_level == Global && rank < n_procs - 1) {
#pragma omp task depend(out: active_edges_task_token.data()[n_threads]) firstprivate(rank, pid) \
            shared(active_edges_per_thread)
            {
#pragma omp critical // debugging
                std::cout << "#" << rank << "0" << pid << "#" << std::endl;
                label_t n_open_edges;
                MPI_Recv(&n_open_edges, 1, label_MPI_t, rank + 1, 1000, comm, MPI_STATUS_IGNORE);
                active_edges_per_thread.back().resize(n_open_edges);
                MPI_Recv(active_edges_per_thread.back().data(), n_open_edges, label_MPI_t, rank + 1, 1001, comm,
                         MPI_STATUS_IGNORE);

                // rebase received labels to translate them into this partition's local numbering
                const label_t own_start = (rank * global_N_) / n_procs;
                const label_t target_start = ((rank + 1) * global_N_) / n_procs;
                const label_t locality_offset = target_start - own_start;

                for (label_t &node_index: active_edges_per_thread.back()) {
                    node_index += locality_offset;
                }
            }
        } else {
            // empty task to fulfill dependencies
#pragma omp task depend(out: active_edges_task_token.data()[n_threads]) firstprivate(rank, pid)
            {
#pragma omp critical // debugging
                std::cout << "#" << rank << "0" << pid << "#" << std::endl;
            }
        }

        // compute edges that reach into target_pid ------------------------------------------------------------
        for (int pid = n_threads - 1; pid >= 0; --pid) {
#pragma omp task \
            depend(in: active_edges_task_token.data()[pid + 1]) \
            depend(out:active_edges_task_token.data()[pid]) \
            firstprivate( pid, rank ) \
            shared(active_edges_per_thread, adjacency_list_)
            {
#pragma omp critical // debugging
                std::cout << "#" << rank << "1" << pid << "#" << std::endl;

                // node indices aren't explicitly stored in AdjacencyList -> nodes are always sorted by index
                // -> the lowest index is immediately known -> can be used to compute if another node is inside or outside this mpi partition
                const label_t N = adjacency_list_.node_offsets.size() - 1;
                const label_t earliest_node = pid * N / n_threads;

                add_new_open_edges(pid);

                for (label_t active_edge: active_edges_per_thread[pid + 1]) {
                    if (active_edge < earliest_node) {
                        active_edges_per_thread[pid].push_back(active_edge);
                    }
                }
            }
        }

        // make sure that the internal writes to active_edges_per_thread[0] are finished and not just the task itself
#pragma omp taskwait

        if (overarching_edges_accuracy_level == Global && rank > 0) {
            // send open edges to the next MPI partition to the left
            const int n_open_edges = active_edges_per_thread[0].size();
            // the limiting part of overarching edges computation is rank 0 who receives its open edges the latest,
            // using non-blocking sends here would only increase the idle time of non-zero ranks

            MPI_Send(&n_open_edges, 1, label_MPI_t, rank - 1, 1000, comm);
            MPI_Send(active_edges_per_thread[0].data(), n_open_edges, label_MPI_t, rank - 1, 1001, comm);
        }

        // compute overarching edges once edges that reach into this thread's partition were received -------------------------------
        // the in-dependency on active_edges[pid] is just there to make sure to forward the active edges data to the next thread first
        for (int pid = n_threads - 1; pid >= 0; --pid) {
#pragma omp task depend(in:active_edges_task_token.data()[pid + 1], active_edges_task_token.data()[pid]) \
            firstprivate( pid, rank) \
            shared(active_edges_per_thread, adjacency_list_, levels_per_thread, overarching_edges_per_level_per_thread)
            {
#pragma omp critical // debugging
                std::cout << "#" << rank << "2" << pid << "#" << std::endl;

                const label_t currently_active_edges = active_edges_per_thread[pid + 1].size();


                std::vector<label_t> starts(adjacency_list_.node_offsets.size());

                for (const auto parent: active_edges_per_thread[pid + 1]) {
                    // negative parent indices mean that the parents got distributed to an earlier partition
                    // do not add negative indices to starts[0], this causes problems on rank 0 when the algorithm does
                    // active edges -= rank[0] because then all those edges that end in an earlier partition get subtracted
                    // even though they are still open
                    assert(
                        parent < starts.size() &&
                        "active edges must not have edges that close in a partition to the right, found a node index outside the local adjacency list size instead");

                    if (parent >= 0) {
                        starts[parent]++;
                    }
                }

                // this debug output prevents the bug where rank 1 (of 2 in total) gets too large sizes
                if (rank == 1 && pid == 0) {
                    std::cout << currently_active_edges << std::endl;
                    for (auto s: starts) {
                        std::cout << std::to_string(s) << " ";
                    }
                    std::cout << std::endl;
                }

                compute_overarching_edges_for_partition(pid, currently_active_edges, starts, levels_per_thread[pid]);
            }
        }
    }

#pragma omp taskwait
}

/**
 * Thread local version of \ref compute_overarching_edges_rank_local. Doesn't do any communication and ignores all
 * edges that start in another partition. Gets called when overarching edges accuracy is set to thread-local.
 * @param levels_per_thread Input vector containing the leveling computed in \ref compute_levels.
 * @param overarching_edges_per_level_per_thread Output vector for level sizes.
 */
void Graph::compute_overarching_edges_thread_local(
    const std::vector<std::vector<std::vector<label_t> > > &levels_per_thread,
    // the output parameter
    std::vector<std::vector<label_t> > &overarching_edges_per_level_per_thread) const {
    const int pid = omp_get_thread_num();
    const std::vector<std::vector<label_t> > &nodes_per_level = levels_per_thread[pid];

    label_t currently_active_edges = 0;
    std::vector<label_t> starts(adjacency_list_.node_offsets.size());
    overarching_edges_per_level_per_thread[pid].resize(nodes_per_level.size());

    for (label_t i = static_cast<label_t>(nodes_per_level.size()) - 1; i >= 0; --i) {
        for (const label_t n: nodes_per_level[i]) {
            currently_active_edges -= starts[n];

            // this line should be useless, each node belongs to exactly one level
            starts[n] = 0;
        }

        overarching_edges_per_level_per_thread[pid][i] = currently_active_edges;

        for (const label_t n: nodes_per_level[i]) {
            for (int j = adjacency_list_.node_offsets[n]; j < adjacency_list_.node_offsets[n + 1]; ++j) {
                const label_t parent = adjacency_list_.parent_indices[j];

                for (const label_t &node: nodes_per_level[i]) {
                    if (node == parent) {
                        std::cout << "source and sink of an edge occur in the same level" << std::endl;
                        break;
                    }
                }

                currently_active_edges++;
                // negative parent indices mean that the parents got distributed to an earlier partition
                // do not add negative indices to starts[0], this causes problems on rank 0 when the algorithm does
                // active edges -= rank[0] because then all those edges that end in an earlier partition get subtracted
                // even though they are still open
                if (parent >= 0) {
                    starts[parent]++;
                }
            }
        }
    }
}

#ifdef BUILD_WITH_PLOTTING
/**
 * Outdated plotting function. Might still work, but \ref plot_leveled_graph in \ref graph_utilities.cpp is the standard option.
 * @param chosen_levels Which nodes to mark as part of a cut.
 * @param nodes_per_level List of levels.
 * @param filename Output filename.
 */
void Graph::plot(const std::vector<label_t> &chosen_levels,
                 const std::vector<std::vector<label_t> > &nodes_per_level, std::string filename) const {
    float radius = 15;
    float diameter = 2 * radius;
    float x_margin = 2 * diameter; // fit 2 nodes between each layer

    // shrink radius if graph is too large
    if (constexpr float target_max_width = 1680; nodes_per_level.size() * (diameter + x_margin) > target_max_width) {
        radius = target_max_width / ((diameter + x_margin) / radius * nodes_per_level.size());
        diameter = 2 * radius;
        x_margin = 2 * diameter;
    }

    float y_margin = diameter; // 1 node margin
    sf::Color normal_layer_color = sf::Color::Black;
    sf::Color selected_layer_color = sf::Color::Blue;
    sf::Vector2f circle_center_offset = sf::Vector2f(radius, radius);
    float window_padding = radius;
    label_t largest_level_size = 0;

    sf::Font font("extern/DejaVuSans.ttf");

    // assumes levels have contiguous labels
    std::vector<bool> selected(nodes_per_level.size(), false);
    for (label_t l: chosen_levels) {
        selected[l] = true;
    }

    std::vector<sf::CircleShape> visual_nodes(adjacency_list_.node_offsets.size() - 1);
    std::vector<sf::Text> visual_node_labels;
    visual_node_labels.reserve(visual_nodes.size());
    std::vector<std::array<sf::Vertex, 2> > visual_edges;

    // compute visual nodes
    // assumes levels are sorted by label
    for (int i = 0; i < nodes_per_level.size(); ++i) {
        const float x_offset = i * (diameter + x_margin) + window_padding;
        float y_offset = 0 + window_padding;

        if (nodes_per_level[i].size() > largest_level_size) {
            largest_level_size = nodes_per_level[i].size();
        }

        for (int j = 0; j < nodes_per_level[i].size(); ++j) {
            sf::CircleShape circle(radius);
            if (selected[i]) {
                circle.setFillColor(selected_layer_color);
            } else {
                circle.setFillColor(normal_layer_color);
            }
            circle.setPosition(sf::Vector2f(x_offset, y_offset + j * (diameter + y_margin)));

            visual_nodes[nodes_per_level[i][j]] = circle;
        }
    }

    for (int i = 0; i < visual_nodes.size(); ++i) {
        sf::Text t(font);
        t.setString(std::to_string(i));
        t.setPosition(visual_nodes[i].getPosition() + sf::Vector2f(radius / 4, radius / 4));

        float num_chars = 0;
        if (i == 0) {
            num_chars = 1;
        } else {
            num_chars = std::floor(std::log10(i) + 1.0);
        }

        int character_size = 0;
        if (num_chars == 1) {
            character_size = 3.0 / 2.0 * radius;
        } else {
            character_size = ((radius * 3.0) / num_chars);
        }

        t.setCharacterSize(character_size);
        visual_node_labels.push_back(t);
    }

    // compute visual edges
    // assumes nodes are sorted by labels
    for (int i = 0; i < adjacency_list_.node_offsets.size() - 1; ++i) {
        const sf::Vector2f n_pos = visual_nodes[i].getPosition();

        for (int j = adjacency_list_.node_offsets[i]; j < adjacency_list_.node_offsets[i + 1]; ++j) {
            const sf::Vector2f p_pos = visual_nodes[adjacency_list_.parent_indices[j]].getPosition();

            const std::array line =
            {
                sf::Vertex{n_pos + circle_center_offset, sf::Color::Black},
                sf::Vertex{p_pos + circle_center_offset, sf::Color::Black}
            };

            visual_edges.push_back(line);
        }
    }

    unsigned window_width = (nodes_per_level.size() - 1) * (diameter + x_margin) + diameter + 2 * window_padding;
    unsigned window_height = (largest_level_size - 1) * (diameter + y_margin) + diameter + 2 * window_padding;

    // todo is radius resizing even needed when drawing to a file?
    sf::RenderTexture renderTexture({window_width, window_height});
    renderTexture.clear(sf::Color::White); // Clear with white background

    for (auto &edge: visual_edges) {
        renderTexture.draw(edge.data(), edge.size(), sf::PrimitiveType::Lines);
    }

    for (int i = 0; i < visual_nodes.size(); ++i) {
        renderTexture.draw(visual_nodes[i]);
        renderTexture.draw(visual_node_labels[i]);
    }

    renderTexture.display();
    sf::Texture texture = renderTexture.getTexture();
    sf::Image screenshot = texture.copyToImage();

    if (screenshot.saveToFile(filename)) {
        std::cout << "Saved levelled_graph.png successfully" << std::endl;
    } else {
        std::cout << "Failed to save the image" << std::endl;
    }
}
#endif

/**
 * Distributes \ref input_adjacency_list evenly to all MPI ranks while rebasing node labels to each rank's local
 * numbering system (s.th. each first node on a partition starts with label 0).
 * @param comm MPI communicator.
 * @param input_adjacency_list Adjacency list that gets distributed. Filled on rank 0.
 */
void Graph::distributed_initialize(MPI_Comm comm, const AdjacencyList &input_adjacency_list) {
    input_adjacency_list.sanity_check();
    adjacency_list_.node_offsets.clear();
    adjacency_list_.parent_indices.clear();

    int rank, nprocs;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &nprocs);

    label_t N;
    if (rank == 0) {
        N = input_adjacency_list.node_offsets.size() - 1;
    }
    // send number of nodes, each rank can then compute together with their rank (if they get a remainder) how many nodes they receive
    MPI_Bcast(&N, 1, label_MPI_t, 0, comm);

    global_N_ = N;

    // communication
    // TODO MPI error handling (does this also include resending the asynchronous messages?)
    if (rank == 0) {
        std::vector<MPI_Request> requests;
        requests.reserve(2 * (nprocs - 1)); // offsets + parents


        for (int neighbour_rank = 1; neighbour_rank < nprocs; ++neighbour_rank) {
            const label_t start = (neighbour_rank * N) / nprocs;
            const label_t end = ((neighbour_rank + 1) * N) / nprocs;

            // send node offsets including sentinel, number of parent indices (= number of elements in the next message) can be derived from that
            MPI_Request req1;
            MPI_Isend(&input_adjacency_list.node_offsets[start], end - start + 1, label_MPI_t, neighbour_rank, 1, comm,
                      &req1);
            requests.push_back(req1);

            const label_t start_node_index = input_adjacency_list.node_offsets[start];
            const label_t next_node_index = input_adjacency_list.node_offsets[end];
            const label_t n_parent_indices = next_node_index - start_node_index;

            // send parent indices
            MPI_Request req2;
            MPI_Isend(&input_adjacency_list.parent_indices[start_node_index], n_parent_indices,
                      label_MPI_t, neighbour_rank, 3, comm, &req2);
            requests.push_back(req2);
        }

        const label_t end = N / nprocs;

        // copy adjacency list for rank 0
        adjacency_list_.node_offsets.resize(end + 1);
        std::copy_n(input_adjacency_list.node_offsets.begin(), end + 1,
                    adjacency_list_.node_offsets.begin());
        label_t n_parent_indices = input_adjacency_list.node_offsets[end];
        std::copy_n(input_adjacency_list.parent_indices.begin(), n_parent_indices,
                    std::back_inserter(adjacency_list_.parent_indices));

        // wait for all non-blocking sends to finish
        MPI_Waitall(requests.size(), requests.data(), MPI_STATUSES_IGNORE);
    } else {
        const label_t start = (rank * N) / nprocs;
        const label_t end = ((rank + 1) * N) / nprocs;

        // receive node offsets
        adjacency_list_.node_offsets.resize(end - start + 1);
        MPI_Recv(adjacency_list_.node_offsets.data(), end - start + 1, label_MPI_t, 0, 1, comm,
                 MPI_STATUS_IGNORE);

        // rebase global node offsets to became local
        const label_t base = adjacency_list_.node_offsets[0];
        for (label_t &offset: adjacency_list_.node_offsets) {
            offset -= base;
        }

        // receive parent indices
        const label_t n_parents = adjacency_list_.node_offsets.back();
        adjacency_list_.parent_indices.resize(n_parents);
        MPI_Recv(adjacency_list_.parent_indices.data(), n_parents, label_MPI_t, 0, 3, comm,
                 MPI_STATUS_IGNORE);

        // rebase parent indices, negative index indicates that the parent is in another MPI rank
        const label_t index_base = start;
        for (label_t &index: adjacency_list_.parent_indices) {
            index -= index_base;
        }
    }

    adjacency_list_.sanity_check();
    // MPI_Barrier(comm);
    // for (int r = 0; r < nprocs; ++r) {
    //     if (r == rank) {
    //         std::cout << std::endl << "rank " + std::to_string(r) << std::endl;
    //         std::cout << "#nodes=" + std::to_string(local_adjacency_list.node_offsets.size() - 1) << std::endl;
    //         std::cout << "#parents=" + std::to_string(local_adjacency_list.parent_indices.size()) << std::endl;
    //         std::cout << "offsets: ";
    //         for (auto &o: local_adjacency_list.node_offsets) {
    //             std::cout << std::to_string(o) << " ";
    //         }
    //         std::cout << std::endl << "parent indices: ";
    //         for (auto &p: local_adjacency_list.parent_indices) {
    //             std::cout << std::to_string(p) << " ";
    //         }
    //         std::cout << std::endl;
    //     }
    //
    //     MPI_Barrier(comm);
    // }
}

/**
 * Something like the inverse of Graph::distributed_initialize. Intended for debugging.
 * Can be used to plot a distributed graph with \ref plot_leveled_graph
 * @param comm MPI communicator.
 * @return gathered and concatenated adjacency list.
 */
AdjacencyList Graph::gather_adjacency_lists(MPI_Comm comm) const {
    AdjacencyList global_al;

    int rank, n_procs;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &n_procs);

    if (rank == 0) {
        std::vector<AdjacencyList> local_lists(n_procs);

        // copy stuff from rank 0
        local_lists[0].parent_indices = adjacency_list_.parent_indices;
        local_lists[0].node_offsets = adjacency_list_.node_offsets;

        for (int i = 1; i < n_procs; ++i) {
            label_t n_parents;
            label_t n_nodes;

            MPI_Recv(&n_parents, 1, label_MPI_t, i, 100, comm, MPI_STATUS_IGNORE);
            MPI_Recv(&n_nodes, 1, label_MPI_t, i, 101, comm, MPI_STATUS_IGNORE);

            local_lists[i].parent_indices.resize(n_parents);
            local_lists[i].node_offsets.resize(n_nodes);

            MPI_Recv(local_lists[i].parent_indices.data(), n_parents, label_MPI_t, i, 102, comm, MPI_STATUS_IGNORE);
            MPI_Recv(local_lists[i].node_offsets.data(), n_nodes, label_MPI_t, i, 103, comm, MPI_STATUS_IGNORE);
        }

        global_al = concatenate_adjacency_lists(local_lists);
    } else {
        const label_t n_parents = adjacency_list_.parent_indices.size();
        const label_t n_nodes = adjacency_list_.node_offsets.size();

        // intended copy
        // rebasing needs mutability but this function should stay const
        std::vector<label_t> parent_indices_cp = adjacency_list_.parent_indices;

        const label_t inverse_base = (rank * global_N_) / n_procs;
        for (label_t &index: parent_indices_cp) {
            index += inverse_base;
        }

        MPI_Send(&n_parents, 1, label_MPI_t, 0, 100, comm);
        MPI_Send(&n_nodes, 1, label_MPI_t, 0, 101, comm);

        MPI_Send(parent_indices_cp.data(), n_parents, label_MPI_t, 0, 102, comm);
        MPI_Send(adjacency_list_.node_offsets.data(), n_nodes, label_MPI_t, 0, 103, comm);
    }

    return global_al;
}

void Graph::dummy_output() const {
    adjacency_list_.sanity_check();
    std::cout << std::to_string(adjacency_list_.node_offsets.size()) << std::endl;
}
