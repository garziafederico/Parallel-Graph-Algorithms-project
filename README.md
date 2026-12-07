# CUTTER - C++ Unweighted T-cut distance-Tolerant Edge vertex Removal
Submission for Parallel Graph Algorithms Software Lab at RWTH Aachen Univeristy by Federico Garzia, Philipp Gurtner, and Joel Kollenberg
for more info about the project, please refer to the [report paper](docs/report.pdf)

## running

```bash
sudo apt install some OpenMP implementation (bin and dev packages)
sudo apt install some MPI implementation (bin and dev packages)

# packages needed for SFML graphics (at least on Linux) if plotting is needed
sudo apt install \
  libfreetype6-dev \
  libx11-dev \
  libxrandr-dev \
  libxcursor-dev \
  libxi-dev \
  libudev-dev \
  libgl1-mesa-dev \
  pkg-config

cmake -B build -DCUTTER_BUILD_WITH_PLOTTING=ON/OFF -DENABLE_SANITIZERS=ON/OFF # sanitizers take ages to compile, was never tested yet
cmake --build build

OMP_NUM_THREADS=2 mpirun -np 4 ./build/src/cutter graph_input_filpath cut_output_filepath num_cuts mindistance "edges-threadlocal"
```

Other edge accuracy levels are currently still broken, so "edges-threadlocal" has to be used.

## docs

```bash
sudo apt-get install doxygen graphviz

doxygen Doxyfile

xdg-open docs/html/index.html
```

## benchmarking

```bash
cmake -B build_release -DCMAKE_BUILD_TYPE=Release -DCUTTER_BUILD_WITH_PLOTTING=OFF
cmake --build build_release
```

then create random graphs with

```bash
./build_release/src/create_graphs N I O output_filepath
```

Where N=#nodes, I=#input_nodes, O=#output_nodes. Keep in mind that N, I, and O are only upper limits. If subgraphs end
up being inactive, they get removed. So in general the actual number of nodes will probably be somewhere between N/2 and
N.
Then run

```bash
# do some OpenMP MPI thread binding stuff that didn't work on my laptop, definitely check if each thread actually has its own core
# otherwise this is no true parallelism
OMP_NUM_THREADS=2 mpirun -np 2 ./build/src/cutter graph_input_filpath cut_output_filepath num_cuts mindistance "edges-threadlocal"
```

The `Invalid MIT-MAGIC-COOKIE-1 key` errors come from MPI and X11 and shouldn't be problematic because cutter doesn't
use graphic windows (only saving to files). There are several approaches to block these errors online, but they don't
always work.

