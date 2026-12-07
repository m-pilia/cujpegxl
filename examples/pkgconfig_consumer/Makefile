# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

PKG ?= cujpegxl
OUT ?= consumer

$(OUT): main.c
	$(CC) $(CFLAGS) $$(pkg-config --cflags $(PKG)) -o $@ $< $(LDFLAGS) $$(pkg-config --libs $(PKG))
