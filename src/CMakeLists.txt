add_executable(cutter)
add_executable(GeneralTests)
add_executable(CreateGraphs)
add_library(Graph)
add_library(GraphCutting)
add_library(lib_for_export)

target_sources(cutter
        PRIVATE
            cutter.cpp

        PUBLIC
            FILE_SET HEADERS
            FILES
            types.h
)

target_sources(CreateGraphs
    PRIVATE
        create_graphs.cpp

        PUBLIC
        FILE_SET HEADERS
        FILES
        types.h

)

target_sources(lib_for_export
    PRIVATE
        lib_for_export.cpp

    PUBLIC
        FILE_SET HEADERS
        FILES
        lib_for_export.h
        types.h

)

target_sources(Graph
    PRIVATE
        Graph.cpp
        graph_utilities.cpp

    PUBLIC
        FILE_SET HEADERS
        FILES
            Graph.h
            graph_utilities.h
)

target_sources(GraphCutting
    PRIVATE
        cut_graph.cpp

    PUBLIC
        FILE_SET HEADERS
        FILES
            cut_graph.h
)

target_link_libraries(cutter
    PRIVATE
        lib_for_export
        Graph
)

target_link_libraries(CreateGraphs
    PRIVATE
        Graph
)

target_link_libraries(lib_for_export
    PRIVATE
        Graph
        GraphCutting
)

target_sources(GeneralTests
    PRIVATE
        general_cutter_tests.cpp
)
target_link_libraries(GeneralTests
    PRIVATE
        lib_for_export
        Graph
        GraphCutting
)