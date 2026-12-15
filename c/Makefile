CC = gcc
CFLAGS = -O2 -fopenmp -Wall -Wextra -std=c99
LDFLAGS = -fopenmp -lm
BUILD_DIR = build

ifeq ($(OS),Windows_NT)
	LIB_EXT = dll
	LIB_PREFIX =
	LIB_FLAGS = -shared -static-libgcc -DTOPK_BUILD_DLL
	CLI_FLAGS = -static
	EXE_EXT = .exe
	MKDIR = if not exist $(BUILD_DIR) mkdir $(BUILD_DIR)
	RM = if exist $(BUILD_DIR) rmdir /s /q $(BUILD_DIR)
else
	UNAME_S := $(shell uname -s)
	ifeq ($(UNAME_S),Darwin)
		LIB_EXT = dylib
	else
		LIB_EXT = so
	endif
	LIB_PREFIX = lib
	LIB_FLAGS = -shared -fPIC
	CLI_FLAGS =
	EXE_EXT =
	MKDIR = mkdir -p $(BUILD_DIR)
	RM = rm -rf $(BUILD_DIR)
endif

LIB_TARGET = $(BUILD_DIR)/$(LIB_PREFIX)topk.$(LIB_EXT)
CLI_TARGET = $(BUILD_DIR)/topk$(EXE_EXT)
OMP_TARGET = $(BUILD_DIR)/topk_omp$(EXE_EXT)

.PHONY: all omp clean

all: $(LIB_TARGET) $(CLI_TARGET) $(OMP_TARGET)

omp: $(OMP_TARGET)

$(BUILD_DIR):
	$(MKDIR)

$(LIB_TARGET): topk.c topk_modelo.c topk.h topk_interno.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(LIB_FLAGS) topk.c topk_modelo.c -o $(LIB_TARGET) $(LDFLAGS)

$(CLI_TARGET): topk_cli.c topk.c topk_modelo.c topk.h topk_interno.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(CLI_FLAGS) topk_cli.c topk.c topk_modelo.c -o $(CLI_TARGET) $(LDFLAGS)

$(OMP_TARGET): topk_omp.c | $(BUILD_DIR)
	$(CC) -O3 -fopenmp -Wall -Wextra -std=c99 topk_omp.c -o $(OMP_TARGET) $(LDFLAGS)

clean:
	$(RM)
