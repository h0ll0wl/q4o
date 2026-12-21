# Host targets (any machine): test, pack. Board targets need CUDA and live further down.
CXX      ?= g++
CXXFLAGS := -std=c++20 -Wall -Wextra -O2 -g -march=native -ffp-contract=off -Icommon -Ipack -Iref -Irun -isystem third_party -fopenmp
SAN      := -fsanitize=address,undefined -fno-sanitize-recover=all
PYTHON   ?= python3
B        := build

COMMON   := $(wildcard common/*.cpp) pack/pack.cpp ref/ref.cpp run/plan.cpp run/cache.cpp run/experts.cpp run/tables.cpp run/request.cpp run/tokenizer.cpp run/chat.cpp run/link.cpp run/commands.cpp
HDRS     := $(wildcard common/*.h pack/*.h ref/*.h run/*.h third_party/*)
TESTS    := $(patsubst tests/%.cpp,$(B)/%,$(wildcard tests/test_*.cpp))

.SECONDARY:
.PHONY: test pack board-test bench engine clean
test: $(TESTS) $(B)/fixture/ok $(B)/q4o-pack
	@set -e; for t in $(TESTS); do $$t $(B)/fixture; done; bash tests/test_convert.sh $(B)/fixture; $(PYTHON) tests/test_bf16_edit.py

$(B)/fixture/ok: tests/make_fixture.py
	@mkdir -p $(B)/fixture
	$(PYTHON) tests/make_fixture.py $(B)/fixture && touch $@

$(B)/san/%.o: %.cpp $(HDRS)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(SAN) -c $< -o $@

$(B)/test_%: tests/test_%.cpp $(COMMON:%.cpp=$(B)/san/%.o) $(HDRS)
	$(CXX) $(CXXFLAGS) $(SAN) $< $(filter %.o,$^) -o $@

pack: $(B)/q4o-pack
$(B)/q4o-pack: pack/main.cpp $(COMMON) $(HDRS)
	@mkdir -p $(B)
	$(CXX) $(CXXFLAGS) $(filter %.cpp,$^) -o $@

# --- board only
NVCC     := /usr/local/cuda/bin/nvcc
NVFLAGS  := -std=c++20 -O3 -arch=sm_87 -Icommon -Ikernels -Itests -Iref -Irun -Xcompiler -march=native,-Wall,-fopenmp
KERNELS  := $(patsubst %.cu,$(B)/%.o,$(wildcard kernels/*.cu)) $(patsubst %.cpp,$(B)/%.o,$(wildcard common/*.cpp))
ENGINE   := $(KERNELS) $(patsubst %,$(B)/run/%.o,plan cache experts tables arena forward prefill mtp state link request) $(B)/ref/ref.o
BOARD_T  := $(patsubst tests/%.cu,$(B)/%,$(wildcard tests/board_*.cu))

$(B)/common/%.o: common/%.cpp $(HDRS)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@
$(B)/kernels/%.o: kernels/%.cu $(HDRS) $(wildcard kernels/*.h kernels/*.cuh)
	@mkdir -p $(@D)
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(B)/ref/%.o $(B)/run/%.o: CXXFLAGS += -O3 -Ikernels -I/usr/local/cuda/include
$(B)/ref/%.o: ref/%.cpp $(HDRS)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@
$(B)/run/%.o: run/%.cpp $(HDRS) kernels/kernels.h
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@
# curl -d without a content type counts as a form, which may have 8 KB otherwise
HTTP     := -DCPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH=16777216
$(B)/run/server.o: CXXFLAGS += $(HTTP)
$(B)/third_party/%.o: third_party/%.cpp third_party/httplib.h Makefile
	@mkdir -p $(@D)
	$(CXX) -std=c++20 -O2 $(HTTP) -c $< -o $@
engine: $(B)/q4o-check $(B)/q4o
ifeq ($(wildcard $(NVCC)),)  # no CUDA: the commands that need no GPU
$(B)/q4o: run/host.cpp $(COMMON) $(HDRS)
	@mkdir -p $(B)
	$(CXX) $(CXXFLAGS) $(filter %.cpp,$^) -o $@
else
$(B)/q4o: $(patsubst %,$(B)/run/%.o,cli commands server worker chat tokenizer) $(B)/third_party/httplib.o $(ENGINE)
	$(NVCC) -arch=sm_87 $^ -lgomp -o $@
endif
$(B)/q4o-check: $(B)/run/check.o $(ENGINE)
	$(NVCC) -arch=sm_87 $^ -lgomp -o $@
$(BOARD_T) $(B)/bench_expert: $(B)/%: tests/%.cu tests/board_util.h $(ENGINE)
	$(NVCC) $(NVFLAGS) $< $(filter %.o,$^) -lgomp -o $@

board-test: $(BOARD_T)
	@set -e; for t in $(BOARD_T); do $$t; done
bench: $(B)/bench_expert

clean:
	rm -rf $(B)
