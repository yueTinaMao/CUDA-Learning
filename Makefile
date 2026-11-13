# 简易 Makefile：编译 topics/<topic>/<src>.cu
# 用法：
#   make topic=00-environment-hello src=vector_add
#   make run  topic=00-environment-hello src=vector_add
#
# 按你的 GPU 修改 ARCH： sm_75 / sm_80 / sm_86 / sm_89 / sm_90

NVCC   ?= nvcc
ARCH   ?= sm_80
FLAGS  := -O3 -arch=$(ARCH) -lineinfo

topic  ?= 00-environment-hello
src    ?= vector_add
FILE   := topics/$(topic)/$(src).cu
BIN    := build/$(topic)__$(src)

.PHONY: all run clean

all:
	@mkdir -p build
	$(NVCC) $(FLAGS) $(FILE) -o $(BIN)
	@echo "built -> $(BIN)"

run: all
	./$(BIN)

clean:
	rm -rf build
