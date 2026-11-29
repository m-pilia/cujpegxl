# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

# The Python limited API only affects the wheel, but sharing one configuration
# lets every x86_64 release artifact reuse the same compiled library.
_X86_64_RELEASE_SETTINGS = {
    "//command_line_option:compilation_mode": "opt",
    "//command_line_option:platforms": str(Label("//platforms:manylinux_2_28_x86_64")),
    "@nanobind_bazel//:py-limited-api": "cp312",
    "@rules_cuda//cuda:archs": "sm_61;sm_75;sm_80;sm_86;sm_89;sm_90;sm_100;sm_120",
}

_JETSON_PLATFORMS = [
    Label("//platforms:jetson_orin_nano_jp62"),
    Label("//platforms:jetson_orin_nano_jp72"),
]

def _x86_64_release_transition_impl(_settings, _attr):
    return _X86_64_RELEASE_SETTINGS

x86_64_release_transition = transition(
    implementation = _x86_64_release_transition_impl,
    inputs = [],
    outputs = _X86_64_RELEASE_SETTINGS.keys(),
)

def _release_transition_impl(settings, _attr):
    if any([platform in _JETSON_PLATFORMS for platform in settings["//command_line_option:platforms"]]):
        # The Jetson build configs already pin the platform and CUDA architecture.
        release_settings = dict(settings)
        release_settings["//command_line_option:compilation_mode"] = "opt"
        return release_settings
    return _X86_64_RELEASE_SETTINGS

_release_transition = transition(
    implementation = _release_transition_impl,
    inputs = _X86_64_RELEASE_SETTINGS.keys(),
    outputs = _X86_64_RELEASE_SETTINGS.keys(),
)

def _release_install_tree_impl(ctx):
    return [DefaultInfo(files = depset([ctx.file.install_tree]))]

release_install_tree = rule(
    implementation = _release_install_tree_impl,
    doc = "An install tree built for release: manylinux_2_28 x86_64 with every " +
          "supported CUDA architecture, or the Jetson platform being built for.",
    attrs = {
        "install_tree": attr.label(
            mandatory = True,
            allow_single_file = True,
            cfg = _release_transition,
        ),
    },
)
