# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

def _version_repository_impl(ctx):
    version = ctx.read(ctx.attr.version_file).strip()
    parts = version.split(".")
    if len(parts) != 3 or not all([part.isdigit() for part in parts]):
        fail("{} must hold a version X.Y.Z, found '{}'".format(ctx.attr.version_file, version))
    ctx.file("BUILD.bazel", "")
    ctx.file("version.bzl", "VERSION = \"{}\"\n".format(version))
    return ctx.repo_metadata(reproducible = True)

version_repository = repository_rule(
    implementation = _version_repository_impl,
    attrs = {
        "version_file": attr.label(mandatory = True, allow_single_file = True),
    },
)
