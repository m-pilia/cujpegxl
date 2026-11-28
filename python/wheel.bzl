# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

def _release_transition_impl(_settings, _attr):
    return {
        "//command_line_option:compilation_mode": "opt",
        "//command_line_option:platforms": str(Label("//platforms:manylinux_2_28_x86_64")),
        "@nanobind_bazel//:py-limited-api": "cp312",
        "@rules_cuda//cuda:archs": "sm_61;sm_75;sm_80;sm_86;sm_89;sm_90;sm_100;sm_120",
    }

_release_transition = transition(
    implementation = _release_transition_impl,
    inputs = [],
    outputs = [
        "//command_line_option:compilation_mode",
        "//command_line_option:platforms",
        "@nanobind_bazel//:py-limited-api",
        "@rules_cuda//cuda:archs",
    ],
)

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
            cfg = _release_transition,
        ),
        "stubgen": attr.label(
            doc = "The extension's nanobind_stubgen target.",
            mandatory = True,
            executable = True,
            cfg = _release_transition,
        ),
    },
)
