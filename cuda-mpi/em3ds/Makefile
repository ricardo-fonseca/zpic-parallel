# Makefile for GPU MPI version (em3ds)
#
# We assume a CUDA-aware MPICH or OpenMPI installation and use the compiler wrappers
# to get MPI compilation options

#--------------------- MPICH + NVIDIA Compilers --------------------

# CUDA-aware MPICH base installation

# CC = mpicc -cc=nvcc
# CFLAGS = -O3

# CXX = mpic++ -CC=nvcc
# CXXFLAGS = -O3

# LDFLAGS  = -forward-unknown-to-host-compiler

#--------------------- OpenMPI + NVIDIA Compilers --------------------

# CUDA-aware OpenMPI base installation
# Also works for NVIDIA HPC-X

CC = nvcc
CFLAGS = -O3
CXX = nvcc
CXXFLAGS = -O3

CFLAGS   += -forward-unknown-to-host-compiler $(shell mpicc  --showme:compile)
CXXFLAGS += -forward-unknown-to-host-compiler $(shell mpic++ --showme:compile)
LDFLAGS  += -forward-unknown-to-host-compiler $(shell mpic++ --showme:link)

#--------------------- FFT Library --------------------

# Add cuFFTMp library (single precision)
LDFLAGS += -lcufftMp -lnvshmem_host -lnvshmem_device

# --------------------------------------------------------------------------- #

# Generate code for compute 8.0 architectue
CXXFLAGS += -arch=sm_80
CFLAGS += -arch=sm_80

# c11 compliance and full warnings
CFLAGS += -Xcompiler -Wall -Xcompiler -std=c11

# c++20 compliance and full warnings
CXXFLAGS += -Xcompiler -Wall -std=c++20 -Wno-unknown-pragmas -Wsign-compare

# Check on register spills and local memory usage
# CXXFLAGS += -Xptxas --warn-on-spills,--warn-on-local-memory-usage

# Debug
# CXXFLAGS += -Xcompiler "-fno-omit-frame-pointer -g -Og"

# --------------------------------------------------------------------------- #
# Shared code locations

# Both locations can be overridden from the command line, e.g.
#   make ZDF_DIR=/path/to/zdf

# Shared classes (core, grid, parallel, part, util)
COMMON_DIR ?= ../common
include $(COMMON_DIR)/common.mk

# ZDF library (separate project, alongside common/)
ZDF_DIR ?= ../../zdf
include $(ZDF_DIR)/zdf.mk

# Include search order: this project first (so shared code can pick up
# project-level headers such as em3ds.hpp), then common/, then ZDF
INCLUDES := -I. $(COMMON_INC) $(ZDF_INC)

CXXFLAGS += $(INCLUDES)
CFLAGS   += $(INCLUDES)

# --------------------------------------------------------------------------- #

# Physics classes
SOURCE = charge.cu current.cu emf.cu laser.cu

SOURCE += density/density.cu
SOURCE += udist/udist.cu
SOURCE += udist/relmax.cu
SOURCE += species.cu

SOURCE += part3d/particles.cu
SOURCE += part3d/particles_q.cu

# Simulation driver (tests / benchmarks such as the Weibel instability)
MAIN = main.cu
TARGET = zpic

# Unit tests (make test)
TEST_MAIN = test.cu
TEST_TARGET = zpic_test

# --------------------------------------------------------------------------- #

OBJDIR := .objs
DEPDIR := .deps

# Objects for each source tree go in their own subdirectory:
#   local   -> $(OBJDIR)/emf.o
#   common/ -> $(OBJDIR)/common/part/particles.o
#   zdf/    -> $(OBJDIR)/zdf/zdf.o
# Shared compiled sources: COMMON_SRC holds the 2D particle code, which em3ds
# does not use; em3ds uses the 3D version instead.
EM3DS_COMMON_SRC := part/sort3d.cu

OBJS := $(patsubst %,$(OBJDIR)/%.o,$(basename $(SOURCE))) \
        $(patsubst %,$(OBJDIR)/common/%.o,$(basename $(EM3DS_COMMON_SRC))) \
        $(patsubst %,$(OBJDIR)/zdf/%.o,$(basename $(ZDF_SRC) $(ZDF_PAR_SRC)))

MAIN_OBJ := $(OBJDIR)/$(basename $(MAIN)).o
TEST_OBJ := $(OBJDIR)/$(basename $(TEST_MAIN)).o

# Set automatic dependency generation
# The dependency file mirrors the object path, e.g.
#   .objs/common/part/sort2d.o -> .deps/common/part/sort2d.d
DEPFILE  = $(patsubst $(OBJDIR)/%.o,$(DEPDIR)/%.d,$@)
DEPFLAGS = -MT $@ -MMD -MP -MF $(DEPFILE)
DEPS := $(patsubst $(OBJDIR)/%.o,$(DEPDIR)/%.d,$(OBJS) $(MAIN_OBJ) $(TEST_OBJ))

CMSG    := $(shell tput bold && tput setaf 3 && echo "[c]" && tput sgr0)
CPPMSG  := $(shell tput bold && tput setaf 4 && echo "[c++]" && tput sgr0)
CUDAMSG := $(shell tput bold && tput setaf 5 && echo "[cuda]" && tput sgr0)
LINKMSG := $(shell tput bold && tput setaf 2 && echo "[link]" && tput sgr0)

.PHONY: all
all: $(TARGET)

.PHONY: test
test: $(TEST_TARGET)

.PHONY: info
info:
	@ tput bold && echo "Compile options" && tput sgr0
	@ echo "[c]     $(CC) $(CFLAGS)"
	@ echo "[c++]   $(CXX) $(CXXFLAGS)"
	@ echo "[ld]    $(CXX) $(CXXFLAGS) $(LDFLAGS)"
	@ tput bold && echo "Shared code" && tput sgr0
	@ echo "common: $(COMMON_DIR)"
	@ echo "zdf:    $(ZDF_DIR)"

$(TARGET) : $(OBJS) $(MAIN_OBJ)
	@echo "$(LINKMSG) $(@F)"
	@$(CXX) $(CXXFLAGS) -o $@ $(OBJS) $(MAIN_OBJ) $(LDFLAGS)

$(TEST_TARGET) : $(OBJS) $(TEST_OBJ)
	@echo "$(LINKMSG) $(@F)"
	@$(CXX) $(CXXFLAGS) -o $@ $(OBJS) $(TEST_OBJ) $(LDFLAGS)

# User simulation, use the zpicc script (../zpicc) to build it. The paths are
# read from the environment, as they may have spaces:
#   SIM_FILE   - simulation file, with its own main()
#   SIM_TARGET - program
#   SIM_DEP    - dependency file
SIM_OBJ := $(OBJDIR)/zpicc/sim.o

.PHONY: objs
objs : $(OBJS)
	@:

.PHONY: sim
sim : $(OBJS)
	@echo "$(CUDAMSG) $$(basename "$$SIM_FILE")"
	@mkdir -p $(dir $(SIM_OBJ))
	@$(CXX) -MMD -MF "$$SIM_DEP" $(CXXFLAGS) --x cu -c -o $(SIM_OBJ) "$$SIM_FILE"
	@echo "$(LINKMSG) $$(basename "$$SIM_TARGET")"
	@$(CXX) $(CXXFLAGS) -o "$$SIM_TARGET" $(OBJS) $(SIM_OBJ) $(LDFLAGS)

# --------------------------------------------------------------------------- #
# Compilation rules
#
# The same set of rules is generated for each source tree:
#   $(1) - source directory prefix (empty for the local project)
#   $(2) - object / dependency subdirectory prefix
#
# Object and dependency subdirectories are created as needed.

define compile_rules

$(OBJDIR)/$(2)%.o : $(1)%.cpp $(DEPDIR)/$(2)%.d
	@echo "$$(CPPMSG) $$(<F)"
	@mkdir -p $$(@D) $$(dir $$(DEPFILE))
	@$$(CXX) $$(DEPFLAGS) $$(CXXFLAGS) --x cu -c -o $$@ $$<

$(OBJDIR)/$(2)%.o : $(1)%.cu $(DEPDIR)/$(2)%.d
	@echo "$$(CUDAMSG) $$(<F)"
	@mkdir -p $$(@D) $$(dir $$(DEPFILE))
	@$$(CXX) $$(DEPFLAGS) $$(CXXFLAGS) -c -o $$@ $$<

$(OBJDIR)/$(2)%.o : $(1)%.c $(DEPDIR)/$(2)%.d
	@echo "$$(CMSG) $$(<F)"
	@mkdir -p $$(@D) $$(dir $$(DEPFILE))
	@$$(CC) $$(DEPFLAGS) $$(CFLAGS) -c -o $$@ $$<

endef

$(eval $(call compile_rules,,))
$(eval $(call compile_rules,$(COMMON_DIR)/,common/))
$(eval $(call compile_rules,$(ZDF_DIR)/,zdf/))

# --------------------------------------------------------------------------- #

.PHONY: clean
clean :
	@echo "[clean] Removing build directory"
	@rm -rf $(OBJDIR)
	@echo "[clean] Removing dependencies directory"
	@rm -rf $(DEPDIR)
	@echo "[clean] Removing build targets"
	@rm -f $(TARGET) $(TEST_TARGET)

$(DEPS):

include $(wildcard $(DEPS))
