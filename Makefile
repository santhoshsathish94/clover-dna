CC     ?= gcc
CFLAGS  = -std=c11 -O3 -Wall -Wextra -Werror
PYTHON ?= python3

.PHONY: all cpu gpu test clean

all: cpu

cpu: bin/clvdna_cpu

gpu: bin/clvdna_gpu bin/clvdna_readmap_gpu bin/clvdna_cross_gpu

bin:
	mkdir -p bin

bin/clvdna_cpu: src/clvdna_cpu.c | bin
	$(CC) $(CFLAGS) -fopenmp $< -ldl -o $@

bin/clvdna_gpu: src/clvdna_gpu.c | bin
	$(CC) $(CFLAGS) -fopenmp $< -ldl -o $@

bin/clvdna_readmap_gpu: src/clvdna_readmap_gpu.c | bin
	$(CC) $(CFLAGS) $< -ldl -o $@

bin/clvdna_cross_gpu: src/clvdna_cross_gpu.c | bin
	$(CC) $(CFLAGS) $< -ldl -lm -o $@

test:
	$(PYTHON) tests/verify_bundle.py

clean:
	rm -rf bin
