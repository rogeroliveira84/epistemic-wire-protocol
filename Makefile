CC ?= gcc
CFLAGS ?= -O3 -march=native -shared -fPIC -Wall -Wextra

all: build/libewp_core.so run

build/libewp_core.so: src/ewp_core.c
	@mkdir -p build
	$(CC) $(CFLAGS) src/ewp_core.c -o build/libewp_core.so

run: build/libewp_core.so
	python3 benchmarks/run_all.py

clean:
	rm -rf build
