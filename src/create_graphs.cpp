/**
 * \file create_graphs.cpp
 * Helper binary for creating graph files.
 *
 * The graph file format is: First line is the number of total nodes. Then each following line has the pattern
 * "<node index> <predecessor index of node>". If a node has multiple predecessors, this pattern is repeated with varying
 * predecessor indices.
 */

#include <fstream>
#include <graph_utilities.h>
#include <iostream>

/**
 * Parses the integer argument at position \ref arg_index.
 * @param argv Argument vector passed to \ref main
 * @param arg_index Index of the argument to be parsed.
 * @return parsed integer value.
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
 * See \ref create_graphs.cpp
 * Arguments are only upper limits. See \ref construct_random_adjacency_list for a detailed explanation.
 * @param argc
 * @param argv must include number of nodes, number of input nodes, number of output nodes and the output file path.
 * @return
 */
int main(int argc, char *argv[]) {
    if (argc != 5) {
        throw std::invalid_argument(
            "needs args for upper limits for number of nodes, input nodes and output nodes and output file path");
    }

    int N = parse_integer_arg(argv, 1);
    int I = parse_integer_arg(argv, 2);
    int O = parse_integer_arg(argv, 3);

    AdjacencyList al = construct_random_adjacency_list(N, I, O);

    std::ofstream out(argv[4]);

    out << al.node_offsets.size() - 1 << std::endl;
    for (label_t i = 0; i < al.node_offsets.size() - 1; i++) {
        for (label_t j = al.node_offsets[i]; j < al.node_offsets[i + 1]; j++) {
            label_t p = al.parent_indices[j];

            out << i << " " << p << std::endl;
        }
    }

    out.flush();
}
