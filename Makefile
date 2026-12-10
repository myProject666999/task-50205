CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -g -Wall -Wextra -Wno-missing-field-initializers -Iinclude -Isrc
# -march=native enables AVX-512; the code has scalar fallbacks but the fast
# path (and the benchmark numbers in README) assume a modern server CPU.
ARCHFLAGS ?= -march=native
LDFLAGS ?= -pthread

SRC := src/forward.cpp src/backward.cpp src/api.cpp
OBJ := $(SRC:.cpp=.o)

.PHONY: all test bench clean

all: test_correctness bench_attn

test: test_correctness
	./test_correctness

test_correctness: $(OBJ) tests/test_correctness.cpp
	$(CXX) $(CXXFLAGS) $(ARCHFLAGS) $^ -o $@ $(LDFLAGS)

bench_attn: $(OBJ) bench/bench.cpp
	$(CXX) $(CXXFLAGS) $(ARCHFLAGS) $^ -o $@ $(LDFLAGS)

bench: bench_attn
	./bench_attn

clean:
	rm -f $(OBJ) test_correctness bench_attn
