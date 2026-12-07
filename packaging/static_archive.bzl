# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

load("@rules_cc//cc:find_cc_toolchain.bzl", "find_cc_toolchain", "use_cc_toolchain")
load("@rules_cc//cc/common:cc_common.bzl", "cc_common")
load("@rules_cc//cc/common:cc_info.bzl", "CcInfo")

def _add_library(object_args, archives, library):
    if library.pic_objects:
        if library.alwayslink:
            object_args.add_all(library.pic_objects)
        else:
            object_args.add("--start-lib")
            object_args.add_all(library.pic_objects)
            object_args.add("--end-lib")
        return library.pic_objects
    archive = library.pic_static_library or library.static_library
    if not archive:
        fail("cannot bundle {}: it provides no object files nor static library".format(library))
    archives.append(archive)
    return [archive]

def _static_archive_impl(ctx):
    cc_toolchain = find_cc_toolchain(ctx)
    member_name = ctx.attr.archive_name.removesuffix(".a")

    keep_list = ctx.actions.declare_file(member_name + ".keep")
    ctx.actions.run(
        executable = ctx.executable._tool,
        arguments = ["keep-list", ctx.file.version_script.path, keep_list.path],
        inputs = [ctx.file.version_script],
        outputs = [keep_list],
        mnemonic = "StaticArchiveKeepList",
    )

    # Lazy objects and archives join the relocatable link only when referenced,
    # as they would in a shared library link. Section groups are dissolved:
    # their signatures are localized below, and a consumer's linker could
    # otherwise discard them in favor of its own same-named groups.
    # The link concatenates .eh_frame sections, and the alignment padding after
    # one whose size is not a multiple of its alignment reads as a table
    # terminator. Prebuilt archives (e.g. the CUDA runtime) can have such sizes,
    # so they go last; the check below verifies the result.
    prelinked = ctx.actions.declare_file(member_name + ".prelinked.o")
    object_args = ctx.actions.args()
    object_args.add_all(["-r", "--force-group-allocation", "-o", prelinked])
    archives = []
    link_inputs = []
    cc_info = cc_common.merge_cc_infos(cc_infos = [dep[CcInfo] for dep in ctx.attr.deps])
    for linker_input in cc_info.linking_context.linker_inputs.to_list():
        for library in linker_input.libraries:
            link_inputs.extend(_add_library(object_args, archives, library))
    ctx.actions.run(
        executable = cc_toolchain.ld_executable,
        arguments = [object_args, ctx.actions.args().add_all(archives)],
        inputs = depset(link_inputs, transitive = [cc_toolchain.all_files]),
        outputs = [prelinked],
        mnemonic = "StaticArchivePrelink",
    )

    hidden = ctx.actions.declare_file(member_name + ".o")
    ctx.actions.run(
        executable = cc_toolchain.objcopy_executable,
        arguments = ["--wildcard", "--keep-global-symbols=" + keep_list.path, prelinked.path, hidden.path],
        inputs = depset([keep_list, prelinked], transitive = [cc_toolchain.all_files]),
        outputs = [hidden],
        mnemonic = "StaticArchiveLocalize",
    )

    archive = ctx.actions.declare_file(ctx.attr.archive_name)
    ctx.actions.run(
        executable = cc_toolchain.ar_executable,
        arguments = ["rcsD", archive.path, hidden.path],
        inputs = depset([hidden], transitive = [cc_toolchain.all_files]),
        outputs = [archive],
        mnemonic = "StaticArchive",
    )

    check = ctx.actions.declare_file(member_name + ".check")
    ctx.actions.run(
        executable = ctx.executable._tool,
        arguments = [
            "check",
            cc_toolchain.nm_executable,
            cc_toolchain.objcopy_executable,
            hidden.path,
            ctx.file.shared_library.path,
            check.path,
        ],
        inputs = depset([hidden, ctx.file.shared_library], transitive = [cc_toolchain.all_files]),
        outputs = [check],
        mnemonic = "StaticArchiveCheck",
    )

    return [
        DefaultInfo(files = depset([archive])),
        OutputGroupInfo(_validation = depset([check])),
    ]

static_archive = rule(
    implementation = _static_archive_impl,
    doc = "A static archive holding a single object prelinked from `deps` and " +
          "the libraries they link statically, in which only the symbols " +
          "`version_script` exports stay global. The object must define exactly " +
          "the symbols `shared_library` exports, and have a well-formed .eh_frame.",
    attrs = {
        "archive_name": attr.string(mandatory = True),
        "deps": attr.label_list(mandatory = True, providers = [CcInfo]),
        "shared_library": attr.label(mandatory = True, allow_single_file = True),
        "version_script": attr.label(mandatory = True, allow_single_file = True),
        "_tool": attr.label(
            default = "//packaging:static_archive",
            executable = True,
            cfg = "exec",
        ),
    },
    fragments = ["cpp"],
    toolchains = use_cc_toolchain(),
)
