CC       ?= gcc
CXX      ?= g++
INC      ?= -I../nicslu202110/include -I.
CFLAGS   ?= -O3 -Wall -Wextra -Wno-unused-parameter -fPIC -std=gnu11
OPT_FMA  ?= -mfma -mavx2
LDFLAGS  ?= -pthread -lm

SRCS = hyperlu_util.c \
       hyperlu_order.c \
       hyperlu_nd.c \
       hyperlu_symbolic.c \
       hyperlu_factor_real.c \
       hyperlu_factor_complex.c \
       hyperlu_mf_real.c \
       hyperlu_mf_complex.c \
       hyperlu_mf_real_ext.c \
       hyperlu_tail_dense.c \
       hyperlu_et_csr.c \
       hyperlu_parallel.c \
       hyperlu_solve.c \
       hyperlu_vtable.c \
       hyperlu_inc.c \
       hyperlu_reuse_solve.c \
       hyperlu_api.c

BUILD   = build
OBJS32  = $(patsubst %.c,$(BUILD)/obj32/%.o,$(SRCS))
OBJS64  = $(patsubst %.c,$(BUILD)/obj64/%.o,$(SRCS))
OBJSNF  = $(patsubst %.c,$(BUILD)/objnf/%.o,$(SRCS))

DEMO_DIR = ../nicslu202110/demo

.PHONY: all libs demos test int64 nofma clean

all: libs demos

libs: $(BUILD)/libhyperlu.a $(BUILD)/libhyperlu.so $(BUILD)/libnicslu.a $(BUILD)/libnicslu.so

nofma: $(BUILD)/libhyperlu_nofma.so

int64: $(BUILD)/libhyperlu_i64.a $(BUILD)/libhyperlu_i64.so

$(BUILD)/obj32/%.o: %.c hyperlu_internal.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(OPT_FMA) $(INC) -c $< -o $@

$(BUILD)/obj64/%.o: %.c hyperlu_internal.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(OPT_FMA) -D__NICS_INT64 $(INC) -c $< -o $@

$(BUILD)/objnf/%.o: %.c hyperlu_internal.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(INC) -c $< -o $@

$(BUILD)/libhyperlu.a: $(OBJS32)
	@mkdir -p $(BUILD)
	ar rcs $@ $^

$(BUILD)/libhyperlu.so: $(OBJS32)
	@mkdir -p $(BUILD)
	$(CC) -shared -o $@ $^ $(LDFLAGS)

$(BUILD)/libnicslu.a: $(BUILD)/libhyperlu.a
	cp -f $< $@

$(BUILD)/libnicslu.so: $(BUILD)/libhyperlu.so
	cp -f $< $@

$(BUILD)/libhyperlu_nofma.so: $(OBJSNF)
	@mkdir -p $(BUILD)
	$(CC) -shared -o $@ $^ $(LDFLAGS)

$(BUILD)/libhyperlu_i64.a: $(OBJS64)
	@mkdir -p $(BUILD)
	ar rcs $@ $^

$(BUILD)/libhyperlu_i64.so: $(OBJS64)
	@mkdir -p $(BUILD)
	$(CC) -shared -o $@ $^ $(LDFLAGS)

demos: $(BUILD)/libhyperlu.so
	@mkdir -p $(BUILD)
	$(CC)  -O3 $(DEMO_DIR)/demo_real.c    -o $(BUILD)/demo_real    -I../nicslu202110/include -L$(BUILD) -lhyperlu -Wl,-rpath,'$$ORIGIN' $(LDFLAGS)
	$(CC)  -O3 $(DEMO_DIR)/demo_complex.c -o $(BUILD)/demo_complex -I../nicslu202110/include -L$(BUILD) -lhyperlu -Wl,-rpath,'$$ORIGIN' $(LDFLAGS)
	$(CC)  -O3 $(DEMO_DIR)/demo.c         -o $(BUILD)/demo         -I../nicslu202110/include -L$(BUILD) -lhyperlu -Wl,-rpath,'$$ORIGIN' $(LDFLAGS)
	$(CXX) -O3 $(DEMO_DIR)/demo.cpp       -o $(BUILD)/demo_cpp     -I../nicslu202110/include -L$(BUILD) -lhyperlu -Wl,-rpath,'$$ORIGIN' $(LDFLAGS)
	$(CXX) -O3 $(DEMO_DIR)/demo2.cpp      -o $(BUILD)/demo2_cpp    -I../nicslu202110/include -L$(BUILD) -lhyperlu -Wl,-rpath,'$$ORIGIN' $(LDFLAGS)

test: demos
	cp -f $(DEMO_DIR)/add20.mtx $(DEMO_DIR)/add20_b.mtx $(BUILD)/
	@echo "=== demo_real ===" && (cd $(BUILD) && ./demo_real)
	@echo "=== demo_complex ===" && (cd $(BUILD) && ./demo_complex)
	@echo "=== demo (C) ===" && (cd $(BUILD) && ./demo)
	@echo "=== demo_cpp (C++ wrapper) ===" && (cd $(BUILD) && ./demo_cpp)
	@echo "=== demo2_cpp (native C++ INicsLU vtable) ===" && (cd $(BUILD) && ./demo2_cpp)

clean:
	rm -rf $(BUILD)
	$(MAKE) -C benchmarks clean || true
