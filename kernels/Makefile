# Standalone RMSNorm harness builds. See README.md.
#   make metal   macOS Metal harness -> .build/rmsnorm_metal
#   make cuda    CUDA harness -> .build/rmsnorm_cuda (nvcc required)
#   make check   compile-only checks; runs no GPU code

CXX      ?= clang++
NVCC     ?= nvcc
NVCC_FLAGS ?=
BUILD    := .build

.PHONY: metal cuda check clean

metal: $(BUILD)/rmsnorm_metal

$(BUILD)/rmsnorm_metal: rmsnorm_metal.mm
	mkdir -p $(BUILD)
	$(CXX) -O2 -std=c++17 -framework Foundation -framework Metal \
		-o $@ $<

cuda: $(BUILD)/rmsnorm_cuda

$(BUILD)/rmsnorm_cuda: rmsnorm_cuda.cu
	mkdir -p $(BUILD)
	$(NVCC) -O3 -std=c++17 $(NVCC_FLAGS) -o $@ $<

# Compile-only checks (no binary is executed):
#  1. Metal host translation unit compiles.
#  2. Embedded shader compiles standalone via xcrun metal.
#  3. adapter.py parses. CUDA has no check here: it needs nvcc; `make cuda`
#     is the check on a CUDA machine.
check:
	mkdir -p $(BUILD)/check
	$(CXX) -O2 -std=c++17 -framework Foundation -framework Metal -c \
		rmsnorm_metal.mm -o $(BUILD)/check/rmsnorm_metal.o
	python3 -c "import pathlib; t=pathlib.Path('rmsnorm_metal.mm').read_text(); s=t.split('R\"METAL(')[1].split(')METAL\"')[0]; pathlib.Path('$(BUILD)/check/rmsnorm.metal').write_text(s)"
	xcrun -sdk macosx metal -c $(BUILD)/check/rmsnorm.metal \
		-o $(BUILD)/check/rmsnorm.air
	python3 -m py_compile adapter.py
	@echo "check: metal host + shader + adapter.py OK (no GPU code ran)"

clean:
	rm -rf $(BUILD)
