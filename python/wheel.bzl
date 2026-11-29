# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

load("//packaging:release.bzl", "x86_64_release_transition")

def _release_extension_impl(ctx):
    extension = ctx.file.extension
    stub = ctx.actions.declare_file(extension.basename.split(".")[0] + ".pyi")
    ctx.actions.run(
        executable = ctx.executable.stubgen,
        arguments = [
            "-m",
            "{}/{}".format(ctx.workspace_name, extension.short_path),
            "-o",
            stub.path,
            "-q",
        ],
        outputs = [stub],
        mnemonic = "NanobindStubgen",
        progress_message = "Generating stubs for %{label}",
    )
    return [DefaultInfo(files = depset([extension, stub]))]

release_extension = rule(
    implementation = _release_extension_impl,
    doc = "A nanobind extension and its stubs, built for manylinux_2_28 x86_64 " +
          "release wheels with every supported CUDA architecture.",
    attrs = {
        "extension": attr.label(
            mandatory = True,
            allow_single_file = True,
            cfg = x86_64_release_transition,
        ),
        "stubgen": attr.label(
            doc = "The extension's nanobind_stubgen target.",
            mandatory = True,
            executable = True,
            cfg = x86_64_release_transition,
        ),
    },
)
