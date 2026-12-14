# Convenience wrapper. CMake + Ninja remains the build system; this Makefile does not replace CMake.
# Not a no-skip test substitute. Run `ctest` separately; tests are not weakened.

CMAKE ?= cmake
CTEST ?= ctest
NINJA ?= ninja
BUILD_DIR ?= build
BUILD_TYPE ?= Release
CMAKE_ARGS ?=
CTEST_ARGS ?= --output-on-failure

.PHONY: all configure build test clean help

all: build

configure:
	$(CMAKE) -B $(BUILD_DIR) -G Ninja -DCMAKE_BUILD_TYPE=$(BUILD_TYPE) -DCMAKE_CXX_STANDARD=20 -DQUANT_BUILD_TESTS=ON -DQUANT_BUILD_BENCHMARKS=ON -DQUANT_BUILD_TOOLS=ON $(CMAKE_ARGS)

build: configure
	$(CMAKE) --build $(BUILD_DIR) --parallel

test: build
	$(CTEST) --test-dir $(BUILD_DIR) $(CTEST_ARGS)

clean:
	$(CMAKE) -E rm -rf $(BUILD_DIR)

help:
	@echo "Targets: configure build test clean"
	@echo "CMake is the source of truth; see CMakeLists.txt and CMakePresets.json"
