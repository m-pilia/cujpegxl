# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Symbol tooling for static archives that mirror a shared library's exports."""

from __future__ import annotations

import argparse
import pathlib
import re
import struct
import subprocess
import tempfile


def write_keep_list(version_script: pathlib.Path, output: pathlib.Path) -> None:
    text = re.sub(r"/\*.*?\*/", "", version_script.read_text(), flags=re.DOTALL)
    sections = re.findall(r"\bglobal:(.*?)(?:\blocal:|})", text, flags=re.DOTALL)
    patterns = [pattern.strip() for section in sections for pattern in section.split(";")]
    patterns = [pattern for pattern in patterns if pattern]
    if not patterns:
        raise SystemExit(f"{version_script}: no global symbol patterns")
    output.write_text("".join(f"{pattern}\n" for pattern in patterns))


def defined_globals(nm: str, path: pathlib.Path, *nm_args: str) -> set[str]:
    result = subprocess.run(
        [nm, *nm_args, "--defined-only", "--extern-only", "--format=just-symbols", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    # Dynamic symbols carry their version node, e.g. `name@@CUJPEGXL_1`.
    return {line.split("@")[0] for line in result.stdout.splitlines() if line}


def check_exports(nm: str, obj: pathlib.Path, shared_library: pathlib.Path) -> None:
    object_symbols = defined_globals(nm, obj)
    shared_symbols = defined_globals(nm, shared_library, "--dynamic")
    if object_symbols != shared_symbols:
        raise SystemExit(
            f"{obj} and {shared_library} define different global symbols\n"
            f"only in the object: {sorted(object_symbols - shared_symbols)}\n"
            f"only in the shared library: {sorted(shared_symbols - object_symbols)}"
        )


def check_eh_frame(objcopy: str, obj: pathlib.Path) -> None:
    with tempfile.TemporaryDirectory() as directory:
        eh_frame_path = pathlib.Path(directory, "eh_frame")
        subprocess.run(
            [objcopy, f"--dump-section=.eh_frame={eh_frame_path}", str(obj), str(pathlib.Path(directory, "copy"))],
            check=True,
        )
        eh_frame = eh_frame_path.read_bytes()
    # Records start with a 32-bit little-endian length (all supported targets
    # are little-endian), 0xffffffff announcing a 64-bit one; a zero length
    # terminates the table.
    offset = 0
    while offset < len(eh_frame):
        (length,) = struct.unpack_from("<I", eh_frame, offset)
        header_size = 4
        if length == 0xFFFFFFFF:
            (length,) = struct.unpack_from("<Q", eh_frame, offset + 4)
            header_size = 12
        if length == 0 and offset + header_size < len(eh_frame):
            raise SystemExit(f"{obj}: .eh_frame terminated at {offset} of {len(eh_frame)} bytes")
        offset += header_size + length
    if offset != len(eh_frame):
        raise SystemExit(f"{obj}: .eh_frame record overruns the section at {offset}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    keep_list = subparsers.add_parser("keep-list", help="symbol patterns a version script exports")
    keep_list.add_argument("version_script", type=pathlib.Path)
    keep_list.add_argument("output", type=pathlib.Path)

    check = subparsers.add_parser(
        "check", help="check an object defines a shared library's exports and has a well-formed .eh_frame"
    )
    check.add_argument("nm")
    check.add_argument("objcopy")
    check.add_argument("object", type=pathlib.Path)
    check.add_argument("shared_library", type=pathlib.Path)
    check.add_argument("output", type=pathlib.Path)

    args = parser.parse_args()
    if args.command == "keep-list":
        write_keep_list(args.version_script, args.output)
    else:
        check_exports(args.nm, args.object, args.shared_library)
        check_eh_frame(args.objcopy, args.object)
        args.output.touch()


if __name__ == "__main__":
    main()
