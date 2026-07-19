FROM ubuntu:24.04

# Avoid interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive

# Install build tools, MPI, and the libraries SFML/Eigen need
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    git \
    openmpi-bin \
    libopenmpi-dev \
    libeigen3-dev \
    libx11-dev \
    libxrandr-dev \
    libxcursor-dev \
    libxi-dev \
    libudev-dev \
    libgl1-mesa-dev \
    libfreetype-dev \
    libflac-dev \
    libvorbis-dev \
    libopenal-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy the source code into the image
WORKDIR /app
COPY . /app

# Build the game_of_life executable using CMake
RUN mkdir -p build && cd build && cmake .. && cmake --build . -j

# Default number of MPI processes (overridable via -e GOL_NUM_MPI_PROCS=N)
ENV GOL_NUM_MPI_PROCS=4

# Use /scratch for input and output files
WORKDIR /scratch

# Run the headless simulation via mpirun
ENTRYPOINT ["/app/docker-entrypoint.sh"]
