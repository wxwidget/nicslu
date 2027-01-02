CC       ?= gcc
LIB_DIR  = ..
INC_DIR  = ../../nicslu202110/include
DATA_DIR = data
BASE_DIR = baselines
TMO      ?= 30
TP_DIR   ?= third_party
HYLU_DIR ?= $(TP_DIR)/hylu
SUBTREELU_DIR ?= $(TP_DIR)/SubtreeLU

REUSE_THREADS   ?= 4
REUSE_STEPS     ?= 20
REUSE_SCENARIOS ?= pt1@0.20,nnz32@0.20,loc:0.01,loc:0.05,rand:0.05,full:1.0
REUSE_DELTA     ?= 0.02
REUSE_BUDGET    ?= 1200
REUSE_TMO       ?= 45

.PHONY: all download download-baselines bench bench-extra eval-dev eval-heldout eval-blind eval-scaling eval-reuse eval-reuse-dev eval-reuse-heldout eval-reuse-blind eval-reuse-circuit clean

all: bench

bench: bench_hyperlu bench_suitesparse bench_nicslu bench_cktso bench_scaling bench_reuse bench_reuse_suitesparse bench_reuse_dlopen

bench_hyperlu: bench_hyperlu.c mm_loader.h $(LIB_DIR)/build/libhyperlu.a
	$(CC) -O3 -I$(INC_DIR) $< $(LIB_DIR)/build/libhyperlu.a -o $@ -pthread -lm

bench_suitesparse: bench_suitesparse.c mm_loader.h
	$(CC) -O3 $< -o $@ -lklu -lumfpack -lamd -lcolamd -lbtf -lcholmod -lsuitesparseconfig -lblas -lm

bench_nicslu: bench_nicslu.c mm_loader.h
	$(CC) -O3 -I$(INC_DIR) $< -o $@ -ldl -lm

bench_cktso: bench_cktso.c mm_loader.h
	$(CC) -O3 $< -o $@ -ldl -lm

bench_reuse: bench_reuse.c mm_loader.h $(LIB_DIR)/build/libhyperlu.a
	$(CC) -O3 -Wall -Wextra -I$(INC_DIR) -I.. $< $(LIB_DIR)/build/libhyperlu.a -o $@ -pthread -lm

bench_reuse_suitesparse: bench_reuse_suitesparse.c mm_loader.h
	$(CC) -O3 -Wall -Wextra $< -o $@ -lklu -lumfpack -lamd -lcolamd -lbtf -lcholmod -lsuitesparseconfig -lblas -lm

bench_reuse_dlopen: bench_reuse_dlopen.c mm_loader.h
	$(CC) -O3 -Wall -Wextra -I$(INC_DIR) $< -o $@ -ldl -lm

# Optional third-party comparison targets (fetched by download_baselines.sh)
bench-extra: bench_hylu bench_subtreelu

bench_hylu: bench_hylu.c mm_loader.h
	$(CC) -O3 -Wall -Wextra $< -o $@ -ldl -lm

bench_subtreelu: bench_subtreelu.cpp mm_loader.h
	$(CXX) -std=c++17 -O3 -Wall -Wextra -I$(SUBTREELU_DIR)/include $< -o $@ \
		-L$(SUBTREELU_DIR)/lib -lsubtree_lu -lpthread -Wl,-rpath,$(abspath $(SUBTREELU_DIR))/lib

download-baselines:
	./download_baselines.sh $(TP_DIR)

bench_scaling: bench_scaling.c mm_loader.h $(LIB_DIR)/build/libhyperlu.a
	$(CC) -O3 -I$(INC_DIR) $< $(LIB_DIR)/build/libhyperlu.a -o $@ -pthread -lm

download:
	python3 download_suitesparse.py --split all --data-dir $(DATA_DIR)

define RUN_LIST
	@: > $(2)
	@while read -r name cat diff is_c path; do \
		[ -z "$$name" ] && continue; \
		tmp=$$(mktemp); \
		printf "%s %s %s %s %s\n" "$$name" "$$cat" "$$diff" "$$is_c" "$$path" > "$$tmp"; \
		line=$$(timeout $(TMO) $(1) "$$tmp" 2>/dev/null | grep "^CSV," | head -n 1 || true); \
		rm -f "$$tmp"; \
		if [ -n "$$line" ]; then echo "$$line" >> $(2); \
		else echo "CSV,$(3),$$name,$$cat,$$diff,$$is_c,0,0,TIMEOUT,-1,-1,-1,-1,-1,-1,0,0,1e9,0,TIMEOUT" >> $(2); fi; \
	done < $(4)
endef

define RUN_REUSE_LIST
	@: > $(2)
	@while read -r name cat diff is_c path; do \
		[ -z "$$name" ] && continue; \
		tmp=$$(mktemp); \
		printf "%s %s %s %s %s\n" "$$name" "$$cat" "$$diff" "$$is_c" "$$path" > "$$tmp"; \
		lines=$$(timeout $(REUSE_TMO) $(1) "$$tmp" $(5) 2>/dev/null | grep "^REUSE," || true); \
		rm -f "$$tmp"; \
		if [ -n "$$lines" ]; then printf "%s\n" "$$lines" >> $(2); \
		else echo "REUSE,$(3),$$name,$$cat,$$diff,$$is_c,0,0,TIMEOUT,-1,0,all,all,0,$(REUSE_DELTA),0,0,0,-1,-1,-1,-1,-1,-1,0,1e9,TIMEOUT" >> $(2); fi; \
	done < $(4)
endef

eval-dev: bench
	@test -f $(DATA_DIR)/dev.list || python3 download_suitesparse.py --split dev --data-dir $(DATA_DIR)
	$(call RUN_LIST,./bench_hyperlu HyperLU,$(DATA_DIR)/hyperlu_dev.csv,HyperLU,$(DATA_DIR)/dev.list)
	$(call RUN_LIST,./bench_suitesparse KLU,$(DATA_DIR)/klu_dev.csv,KLU,$(DATA_DIR)/dev.list)
	$(call RUN_LIST,./bench_suitesparse UMFPACK,$(DATA_DIR)/umfpack_dev.csv,UMFPACK,$(DATA_DIR)/dev.list)
	python3 eval_compare.py --title "DEV (21 matrices)" --hyperlu $(DATA_DIR)/hyperlu_dev.csv \
		--baselines $(DATA_DIR)/klu_dev.csv,$(DATA_DIR)/umfpack_dev.csv,$(BASE_DIR)/nicslu202110_dev.csv,$(BASE_DIR)/cktso_dev.csv

eval-heldout: bench
	@test -f $(DATA_DIR)/heldout.list || python3 download_suitesparse.py --split heldout --data-dir $(DATA_DIR)
	$(call RUN_LIST,./bench_hyperlu HyperLU,$(DATA_DIR)/hyperlu_heldout.csv,HyperLU,$(DATA_DIR)/heldout.list)
	$(call RUN_LIST,./bench_suitesparse KLU,$(DATA_DIR)/klu_heldout.csv,KLU,$(DATA_DIR)/heldout.list)
	$(call RUN_LIST,./bench_suitesparse UMFPACK,$(DATA_DIR)/umfpack_heldout.csv,UMFPACK,$(DATA_DIR)/heldout.list)
	python3 eval_compare.py --title "HELDOUT (15 matrices)" --hyperlu $(DATA_DIR)/hyperlu_heldout.csv \
		--baselines $(DATA_DIR)/klu_heldout.csv,$(DATA_DIR)/umfpack_heldout.csv,$(BASE_DIR)/nicslu202110_heldout.csv,$(BASE_DIR)/cktso_heldout.csv

eval-blind: bench
	@test -f $(DATA_DIR)/blind.list || python3 download_suitesparse.py --split blind --data-dir $(DATA_DIR)
	$(call RUN_LIST,./bench_hyperlu HyperLU,$(DATA_DIR)/hyperlu_blind.csv,HyperLU,$(DATA_DIR)/blind.list)
	$(call RUN_LIST,./bench_suitesparse KLU,$(DATA_DIR)/klu_blind.csv,KLU,$(DATA_DIR)/blind.list)
	$(call RUN_LIST,./bench_suitesparse UMFPACK,$(DATA_DIR)/umfpack_blind.csv,UMFPACK,$(DATA_DIR)/blind.list)
	python3 eval_compare.py --title "BLIND UNSEEN (15 matrices)" --hyperlu $(DATA_DIR)/hyperlu_blind.csv \
		--baselines $(DATA_DIR)/klu_blind.csv,$(DATA_DIR)/umfpack_blind.csv,$(BASE_DIR)/nicslu202110_blind.csv,$(BASE_DIR)/cktso_blind.csv

eval-scaling: bench_scaling
	@test -f $(DATA_DIR)/dev.list || python3 download_suitesparse.py --split dev --data-dir $(DATA_DIR)
	./bench_scaling $(DATA_DIR)/dev.list 1,2,3,4 > $(DATA_DIR)/scaling_dev.csv
	python3 eval_scaling.py $(DATA_DIR)/scaling_dev.csv

eval-reuse: eval-reuse-dev

eval-reuse-dev: bench_reuse bench_reuse_suitesparse
	@test -f $(DATA_DIR)/dev.list || python3 download_suitesparse.py --split dev --data-dir $(DATA_DIR)
	$(call RUN_REUSE_LIST,./bench_reuse HyperLU,$(DATA_DIR)/reuse_hyperlu_dev.csv,HyperLU,$(DATA_DIR)/dev.list,--threads $(REUSE_THREADS) --steps $(REUSE_STEPS) --scenarios $(REUSE_SCENARIOS) --delta $(REUSE_DELTA) --budget $(REUSE_BUDGET))
	$(call RUN_REUSE_LIST,./bench_reuse_suitesparse KLU,$(DATA_DIR)/reuse_klu_dev.csv,KLU,$(DATA_DIR)/dev.list,--steps $(REUSE_STEPS) --scenarios $(REUSE_SCENARIOS) --delta $(REUSE_DELTA) --budget $(REUSE_BUDGET))
	$(call RUN_REUSE_LIST,./bench_reuse_suitesparse UMFPACK,$(DATA_DIR)/reuse_umfpack_dev.csv,UMFPACK,$(DATA_DIR)/dev.list,--steps $(REUSE_STEPS) --scenarios $(REUSE_SCENARIOS) --delta $(REUSE_DELTA) --budget $(REUSE_BUDGET))
	python3 eval_reuse.py --title "REUSE DEV (21 matrices)" \
		--csv $(DATA_DIR)/reuse_hyperlu_dev.csv,$(DATA_DIR)/reuse_klu_dev.csv,$(DATA_DIR)/reuse_umfpack_dev.csv

eval-reuse-heldout: bench_reuse bench_reuse_suitesparse
	@test -f $(DATA_DIR)/heldout.list || python3 download_suitesparse.py --split heldout --data-dir $(DATA_DIR)
	$(call RUN_REUSE_LIST,./bench_reuse HyperLU,$(DATA_DIR)/reuse_hyperlu_heldout.csv,HyperLU,$(DATA_DIR)/heldout.list,--threads $(REUSE_THREADS) --steps $(REUSE_STEPS) --scenarios $(REUSE_SCENARIOS) --delta $(REUSE_DELTA) --budget $(REUSE_BUDGET))
	$(call RUN_REUSE_LIST,./bench_reuse_suitesparse KLU,$(DATA_DIR)/reuse_klu_heldout.csv,KLU,$(DATA_DIR)/heldout.list,--steps $(REUSE_STEPS) --scenarios $(REUSE_SCENARIOS) --delta $(REUSE_DELTA) --budget $(REUSE_BUDGET))
	$(call RUN_REUSE_LIST,./bench_reuse_suitesparse UMFPACK,$(DATA_DIR)/reuse_umfpack_heldout.csv,UMFPACK,$(DATA_DIR)/heldout.list,--steps $(REUSE_STEPS) --scenarios $(REUSE_SCENARIOS) --delta $(REUSE_DELTA) --budget $(REUSE_BUDGET))
	python3 eval_reuse.py --title "REUSE HELDOUT (15 matrices)" \
		--csv $(DATA_DIR)/reuse_hyperlu_heldout.csv,$(DATA_DIR)/reuse_klu_heldout.csv,$(DATA_DIR)/reuse_umfpack_heldout.csv

eval-reuse-blind: bench_reuse bench_reuse_suitesparse
	@test -f $(DATA_DIR)/blind.list || python3 download_suitesparse.py --split blind --data-dir $(DATA_DIR)
	$(call RUN_REUSE_LIST,./bench_reuse HyperLU,$(DATA_DIR)/reuse_hyperlu_blind.csv,HyperLU,$(DATA_DIR)/blind.list,--threads $(REUSE_THREADS) --steps $(REUSE_STEPS) --scenarios $(REUSE_SCENARIOS) --delta $(REUSE_DELTA) --budget $(REUSE_BUDGET))
	$(call RUN_REUSE_LIST,./bench_reuse_suitesparse KLU,$(DATA_DIR)/reuse_klu_blind.csv,KLU,$(DATA_DIR)/blind.list,--steps $(REUSE_STEPS) --scenarios $(REUSE_SCENARIOS) --delta $(REUSE_DELTA) --budget $(REUSE_BUDGET))
	$(call RUN_REUSE_LIST,./bench_reuse_suitesparse UMFPACK,$(DATA_DIR)/reuse_umfpack_blind.csv,UMFPACK,$(DATA_DIR)/blind.list,--steps $(REUSE_STEPS) --scenarios $(REUSE_SCENARIOS) --delta $(REUSE_DELTA) --budget $(REUSE_BUDGET))
	python3 eval_reuse.py --title "REUSE BLIND (15 matrices)" \
		--csv $(DATA_DIR)/reuse_hyperlu_blind.csv,$(DATA_DIR)/reuse_klu_blind.csv,$(DATA_DIR)/reuse_umfpack_blind.csv

eval-reuse-circuit: bench_reuse bench_reuse_suitesparse
	@awk '$$2=="Circuit" || $$2=="Power_Grid"' $(DATA_DIR)/dev.list $(DATA_DIR)/heldout.list $(DATA_DIR)/blind.list > $(DATA_DIR)/circuit.list
	$(call RUN_REUSE_LIST,./bench_reuse HyperLU,$(DATA_DIR)/reuse_hyperlu_circuit.csv,HyperLU,$(DATA_DIR)/circuit.list,--threads $(REUSE_THREADS) --steps $(REUSE_STEPS) --scenarios $(REUSE_SCENARIOS) --delta $(REUSE_DELTA) --budget $(REUSE_BUDGET))
	$(call RUN_REUSE_LIST,./bench_reuse_suitesparse KLU,$(DATA_DIR)/reuse_klu_circuit.csv,KLU,$(DATA_DIR)/circuit.list,--steps $(REUSE_STEPS) --scenarios $(REUSE_SCENARIOS) --delta $(REUSE_DELTA) --budget $(REUSE_BUDGET))
	$(call RUN_REUSE_LIST,./bench_reuse_suitesparse UMFPACK,$(DATA_DIR)/reuse_umfpack_circuit.csv,UMFPACK,$(DATA_DIR)/circuit.list,--steps $(REUSE_STEPS) --scenarios $(REUSE_SCENARIOS) --delta $(REUSE_DELTA) --budget $(REUSE_BUDGET))
	python3 eval_reuse.py --title "REUSE CIRCUIT & POWER_GRID" \
		--csv $(DATA_DIR)/reuse_hyperlu_circuit.csv,$(DATA_DIR)/reuse_klu_circuit.csv,$(DATA_DIR)/reuse_umfpack_circuit.csv

clean:
	rm -f bench_hyperlu bench_suitesparse bench_nicslu bench_cktso bench_scaling bench_hylu bench_subtreelu bench_reuse bench_reuse_suitesparse bench_reuse_dlopen

