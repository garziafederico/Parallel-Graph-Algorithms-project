cmake_minimum_required(VERSION 3.23)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

project(Cutter VERSION 0.1.0)

find_package(MPI REQUIRED)
find_package(OpenMP REQUIRED)

configure_file(
        ${CMAKE_SOURCE_DIR}/extern/DejaVuSans.ttf
        ${CMAKE_BINARY_DIR}/src/extern/DejaVuSans.ttf # this is a workaround for clion
        COPYONLY
)

option(ENABLE_SANITIZERS "Enable ASan and UBSan" OFF)
option(CUTTER_BUILD_WITH_PLOTTING "Enable graph plotting with SFML" ON)

message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")

if (CUTTER_BUILD_WITH_PLOTTING)
    message("Plotting with SFML: ON")
    add_compile_definitions(BUILD_WITH_PLOTTING)
else ()
    message("Plotting with SFML: OFF")
endif ()

# TODO this is probably compiler specific
# TODO compiling with sanitizers takes absurdly long, this is currently useless
if (ENABLE_SANITIZERS)
    add_compile_options(
            -fsanitize=address,undefined
            -fno-omit-frame-pointer
            -g
    )
    add_link_options(
            -fsanitize=address,undefined
    )
endif ()

include(FetchContent)

FetchContent_Declare(
        highs
        GIT_REPOSITORY https://github.com/ERGO-Code/HiGHS.git
        GIT_TAG v1.12.0
)

if (CUTTER_BUILD_WITH_PLOTTING)
    set(SFML_BUILD_AUDIO FALSE)
    set(SFML_BUILD_NETWORK FALSE)
    set(SFML_BUILD_EXAMPLES FALSE)
    set(SFML_BUILD_DOC FALSE)

    FetchContent_Declare(
            sfml
            GIT_REPOSITORY https://github.com/SFML/SFML.git
            GIT_TAG 3.0.2
    )
    FetchContent_MakeAvailable(sfml)
endif ()

    FetchContent_MakeAvailable(highs)


add_subdirectory(src)

target_link_libraries(cutter
        PRIVATE
        MPI::MPI_CXX
        OpenMP::OpenMP_CXX
)

target_link_libraries(lib_for_export
        PRIVATE
        MPI::MPI_CXX
        OpenMP::OpenMP_CXX
)

target_link_libraries(GeneralTests
    PRIVATE
        MPI::MPI_CXX
        OpenMP::OpenMP_CXX
)

target_link_libraries(CreateGraphs
        PRIVATE
        MPI::MPI_CXX
        OpenMP::OpenMP_CXX

)

target_link_libraries(GraphCutting
        PRIVATE
        highs
        MPI::MPI_CXX
        OpenMP::OpenMP_CXX
)

if (CUTTER_BUILD_WITH_PLOTTING)
    target_link_libraries(Graph
            PRIVATE
            sfml-graphics
            sfml-window
            sfml-system
            MPI::MPI_CXX
            OpenMP::OpenMP_CXX
    )

else ()
    target_link_libraries(Graph
            PRIVATE
            MPI::MPI_CXX
            OpenMP::OpenMP_CXX
    )

endif ()
