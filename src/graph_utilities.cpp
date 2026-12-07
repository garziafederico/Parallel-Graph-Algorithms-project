/**
 * \file graph_utilities.cpp
 * General utility functions for graphs that don't need access to the interiors of a graph.
 * Includes random adjacency list construction, adjacency list printing, concatenating graph level lists and adjacency lists.
 * and plotting leveled graphs
 */

#include <iostream>
#include <cassert>
#include <random>
#include <graph_utilities.h>
#include <omp.h>
#include <types.h>

#ifdef BUILD_WITH_PLOTTING
#include <SFML/Graphics.hpp>
#endif

/**
 * Biased draws to prefer short edges to make graphs more realistic when drawing predecessors.
 * @param start Interval start, inclusive.
 * @param end Interval end, exclusive.
 * @param inverse_bias between 0 and 1, the smaller the inverse_bias the stronger the bias towards \ref end.
 * @return random biased draw in [\ref start, \ref end)
 *
 * Todo: due to \ref end being exclusive and the usage in \ref construct_random_adjacency_list, there are probably no
 *  edges between nodes v_i and v_{i + 1}. Maybe include this type of edge.
 */
label_t biased_draw(const label_t start, const label_t end, const double inverse_bias = 0.1) {
    //std::random_device rd;
    // static to avoid resetting the rng
    static constexpr unsigned int seed = 4;
    static std::mt19937 gen(seed);
    static std::uniform_real_distribution<double> dist(0.0, 1.0);

    const double r = dist(gen);

    return static_cast<label_t>(start + (end - start) * pow(r, inverse_bias));
}

/**
 * Marks subgraphs starting in \ref root_index as active. Used for finding separated graph components and removing them in \ref construct_random_adjacency_lists.
 * @param l Adjacency list.
 * @param node_is_active Contains is-active status for each node.
 * @param root_index Label of the node from which this function call starts.
 */
void mark_subgraph_active(AdjacencyList &l, std::vector<bool> &node_is_active, const label_t root_index) {
    assert(
        root_index + 1 < l.node_offsets.size() &&
        "somehow got past sentinel in setting is-active for newly constructed graph");

    // skip subtrees that already got marked
    // nodes can have multiple outgoing edges so going from the adjacency list, they are marked several times
    if (node_is_active[root_index]) {
        return;
    }

    node_is_active[root_index] = true;
    for (int i = l.node_offsets[root_index]; i < l.node_offsets[root_index + 1]; ++i) {
        mark_subgraph_active(l, node_is_active, l.parent_indices[i]);
    }
}

/**
 * Randomly constructs the adjacency list of a graph consisting of a single component. First builds a random graph
 * with biased draws via \ref biased_draw, then detects separated graph components via \ref mark_subgraph_active and removes them.
 * This results most of the time in smaller graphs than specified by \ref N, \ref I and \ref O.
 *
 * @param N Upper limit for total number of nodes.
 * @param I Upper limit for number of input nodes.
 * @param O Upper limit for number of output nodes.
 * @return randomly initialized adjacency list of a graph that consists of a single component.
 */
AdjacencyList construct_random_adjacency_list(const label_t N, const label_t I, const label_t O) {
    if (I <= 0 || N <= 0 || O <= 0) {
        throw std::logic_error("N, I and O must be greater than 0.");
    }
    if (N < I + O) {
        throw std::logic_error("N must be greater than or equals I + O.");
    }
    AdjacencyList l;
    //std::vector<Node> l;
    l.node_offsets.reserve(N + 1);

    // add input nodes
    l.addNodes(I);

    // add normal and end nodes
    for (label_t i = I; i < N; ++i) {
        // limit max edge length to keep graphs realistic for very large N
        const label_t parent_a = biased_draw(std::max(0, i - 1000), i - 1);
        const label_t parent_b = biased_draw(std::max(0, i - 1000), i - 1);

        assert(parent_a < i && parent_b < i && "parents have to be earlier in the graph than the current node");

        l.addNode();
        l.parent_indices.push_back(parent_a);
        if (parent_a != parent_b) {
            l.parent_indices.push_back(parent_b);
        }
    }

    // sentinel node
    l.addNode();

    // filter inactive nodes
    // first set is-active status on each node
    std::vector<bool> node_is_active(N + 1, false);
    for (label_t i = N - O; i < N; ++i) {
        mark_subgraph_active(l, node_is_active, i);
    }

    // then copy active nodes to new adjacency list while relabeling parent indices
    // can probably also be done in-situ with more complex logic
    AdjacencyList active_l;
    std::vector<label_t> old_to_new_label(N);
    for (label_t i = 0; i < N; ++i) {
        if (node_is_active[i]) {
            old_to_new_label[i] = active_l.node_offsets.size();
            active_l.addNode();
            for (label_t j = l.node_offsets[i]; j < l.node_offsets[i + 1]; ++j) {
                assert(node_is_active[l.parent_indices[j]] && "somehow an active node has an inactive parent");

                active_l.parent_indices.push_back(old_to_new_label[l.parent_indices[j]]);
            }
        }
    }
    // add sentinel
    active_l.node_offsets.push_back(active_l.parent_indices.size());

    active_l.node_offsets.shrink_to_fit();
    active_l.parent_indices.shrink_to_fit();

    return active_l;
}

/**
 * Print \ref adjacency_list on the terminal.
 * @param adjacency_list Adjacency list to be printed.
 */
void print_adjacency_list(const AdjacencyList &adjacency_list) {
    std::string s;
    s += "[";

    bool first = true;
    for (label_t n = 0; n < adjacency_list.node_offsets.size() - 1; ++n) {
        if (!first) {
            s += ", ";
        }
        first = false;

        s += "{";
        s += "#" + std::to_string(n) + ": [";

        bool parent_first = true;
        for (label_t p = adjacency_list.node_offsets[n]; p < adjacency_list.node_offsets[n + 1]; ++p) {
            if (!parent_first) {
                s += ", ";
            }
            parent_first = false;
            s += std::to_string(adjacency_list.parent_indices[p]);
        }

        s += "]}";
    }

    s += "]";
    std::cout << s << std::endl;
}

/**
 * Not implemented yet.
 * @param graph_level_list
 */
void print_graph_level_list(const GraphLevelList &graph_level_list) {
    /**
     *      todo implement
     *      after problems are corrected: add markers to plotting
     */

    // std::string s;
    // s += "[";
    //
    // bool first = true;
    // for (label_t n = 0; n < adjacency_list.node_offsets.size() - 1; ++n) {
    //     if (!first) {
    //         s += ", ";
    //     }
    //     first = false;
    //
    //     s += "{";
    //     s += "#" + std::to_string(n) + ": [";
    //
    //     bool parent_first = true;
    //     for (label_t p = adjacency_list.node_offsets[n]; p < adjacency_list.node_offsets[n + 1]; ++p) {
    //         if (!parent_first) {
    //             s += ", ";
    //         }
    //         parent_first = false;
    //         s += std::to_string(adjacency_list.parent_indices[p]);
    //     }
    //
    //     s += "]}";
    // }
    //
    // s += "]";
    // std::cout << s << std::endl;
}

/**
 * Concatenates adjacency lists. Does not rebase node labels!!
 * Todo: Same logic as other concatenation functions, do the abstract class described in \ref AdjacencyList and
 *  avoid the code duplication here as well.
 * @param lists
 * @return
 */
AdjacencyList concatenate_adjacency_lists(const std::vector<AdjacencyList> &lists) {
    // todo reserve space
    AdjacencyList concatenated_list;

    for (int i = 0; i < lists.size(); ++i) {
        const label_t new_offsets_base = concatenated_list.parent_indices.size();
        for (int j = 0; j < lists[i].node_offsets.size() - 1; ++j) {
            concatenated_list.node_offsets.push_back(lists[i].node_offsets[j] + new_offsets_base);
        }

        concatenated_list.parent_indices.insert(concatenated_list.parent_indices.end(), lists[i].parent_indices.begin(),
                                                lists[i].parent_indices.end());
    }

    // add sentinel
    concatenated_list.node_offsets.push_back(concatenated_list.parent_indices.size());

    return concatenated_list;
}

/**
 * Concatenates graph level lists. Does not rebase node labels!!
 * Todo: Same logic as other concatenation functions, do the abstract class described in \ref AdjacencyList and
 *  avoid the code duplication here as well.
 * @param levels
 * @return
 */
GraphLevelList concatenate_graph_level_lists(const std::vector<GraphLevelList> &levels) {
    //todo reserve space
    GraphLevelList concatenated_list;

    for (int i = 0; i < levels.size(); ++i) {
        const label_t new_offsets_base = concatenated_list.node_indices.size();
        for (int j = 0; j < levels[i].level_offsets.size() - 1; ++j) {
            concatenated_list.level_offsets.push_back(levels[i].level_offsets[j] + new_offsets_base);
        }

        concatenated_list.level_sizes.insert(concatenated_list.level_sizes.end(), levels[i].level_sizes.begin(),
                                             levels[i].level_sizes.end());
        concatenated_list.node_indices.insert(concatenated_list.node_indices.end(), levels[i].node_indices.begin(),
                                              levels[i].node_indices.end());
    }

    // add sentinel
    concatenated_list.level_offsets.push_back(concatenated_list.node_indices.size());

    return concatenated_list;
}

#ifdef BUILD_WITH_PLOTTING
/**
 * Creates a plot of graph \ref al that is leveled as in \ref levels and cut as in \ref cl and saves it to \ref filename.
 * Also plots level sizes.
 * Todo: mark mpi partitions, mark omp partitions
 *
 * @param cl Some set of cuts of \ref al.
 * @param levels Some leveling for \ref al.
 * @param al Adjacency list of the graph to be plotted.
 * @param n_procs Currently unused, meant for marking partitions.
 * @param filename Filepath for the output file.
 */
void plot_leveled_graph(const CutList &cl, const GraphLevelList &levels, const AdjacencyList &al, const int n_procs,
                        std::string filename) {
    assert(
        levels.node_indices.size() == al.node_offsets.size() - 1 &&
        "Nodes of GraphLevelList and of AdjacencyList have to be the same");

    float radius = 15;
    float diameter = 2 * radius;
    float window_padding = radius;
    float x_margin = 2 * diameter; // fit 2 nodes between each layer
    float y_margin = diameter; // 1 node margin + space for level sizes

    float node_x_offset = window_padding;
    float node_y_offset = window_padding + diameter;

    sf::Color normal_layer_color = sf::Color::Black;
    sf::Color selected_layer_color = sf::Color::Blue;
    sf::Vector2f circle_center_offset = sf::Vector2f(radius, radius);
    label_t largest_level_length = 0;

    sf::Font font("extern/DejaVuSans.ttf");

    // mark nodes that are part of a cut
    std::vector<bool> selected(levels.node_indices.size(), false);
    for (int node_index: cl.node_indices) {
        selected[node_index] = true;
    }

    // create SFML shapes
    std::vector<sf::CircleShape> visual_nodes(levels.node_indices.size());
    std::vector<sf::Text> visual_node_labels;
    visual_node_labels.reserve(visual_nodes.size());
    std::vector<std::array<sf::Vertex, 2> > visual_edges;

    // compute visual nodes
    for (int i = 0; i < levels.level_offsets.size() - 1; ++i) {
        const float x_offset = i * (diameter + x_margin) + node_x_offset;
        float y_offset = node_y_offset;

        largest_level_length = std::max(largest_level_length, levels.level_offsets[i + 1] - levels.level_offsets[i]);

        for (int j = levels.level_offsets[i], k = 0; j < levels.level_offsets[i + 1]; ++j, ++k) {
            sf::CircleShape circle(radius);
            if (selected[levels.node_indices[j]]) {
                circle.setFillColor(selected_layer_color);
            } else {
                circle.setFillColor(normal_layer_color);
            }
            circle.setPosition(sf::Vector2f(x_offset, y_offset + k * (diameter + y_margin)));

            visual_nodes[levels.node_indices[j]] = circle;
        }
    }

    // add node labels
    for (int i = 0; i < visual_nodes.size(); ++i) {
        sf::Text t(font);
        t.setString(std::to_string(i));
        t.setPosition(visual_nodes[i].getPosition() + sf::Vector2f(radius / 4, radius / 4));

        // this tries to approximate the font size s. th. the label still fits in the circle shape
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
            character_size = ((radius * 2.5) / num_chars);
        }

        t.setCharacterSize(character_size);
        visual_node_labels.push_back(t);
    }

    // compute visual edges
    for (int i = 0; i < al.node_offsets.size() - 1; ++i) {
        const sf::Vector2f n_pos = visual_nodes[i].getPosition();

        for (int j = al.node_offsets[i]; j < al.node_offsets[i + 1]; ++j) {
            const sf::Vector2f p_pos = visual_nodes[al.parent_indices[j]].getPosition();

            const std::array line =
            {
                sf::Vertex{n_pos + circle_center_offset, sf::Color::Black},
                sf::Vertex{p_pos + circle_center_offset, sf::Color::Black}
            };

            visual_edges.push_back(line);
        }
    }

    // mark MPI partition borders


    // mark OpenMP partition borders
    int n_threads;

#pragma omp parallel
#pragma omp single
    n_threads = omp_get_num_threads();

    // create window and draw SFML shapes
    unsigned window_width = (levels.level_sizes.size() - 1) * (diameter + x_margin) + diameter + 2 * window_padding;
    unsigned window_height = (largest_level_length - 1) * (diameter + y_margin) + diameter + 2 * window_padding;

    sf::RenderTexture renderTexture({window_width, window_height});
    renderTexture.clear(sf::Color::White); // Clear with white background

    for (auto &edge: visual_edges) {
        renderTexture.draw(edge.data(), edge.size(), sf::PrimitiveType::Lines);
    }

    for (int i = 0; i < visual_nodes.size(); ++i) {
        renderTexture.draw(visual_nodes[i]);
        renderTexture.draw(visual_node_labels[i]);
    }

    // plot level sizes
    for (int i = 0; i < levels.level_sizes.size(); ++i) {
        const float char_size = radius;
        const float x = i * (diameter + x_margin) + window_padding
                        // center level size plot
                        + 0.5 * diameter - 0.5 * char_size;
        const float y = window_padding;

        sf::Text t(font);
        t.setString(std::to_string(levels.level_sizes[i]));
        t.setPosition(sf::Vector2f(x, y));
        t.setFillColor(sf::Color::Black);

        t.setCharacterSize(char_size);
        renderTexture.draw(t);
    }

    renderTexture.display();
    sf::Texture texture = renderTexture.getTexture();
    sf::Image screenshot = texture.copyToImage();

    if (screenshot.saveToFile(filename)) {
        std::cout << "Saved " << filename << " successfully" << std::endl;
    } else {
        std::cout << "Failed to save the image" << std::endl;
    }
}
#endif
