# System sysroots

Each sysroot repository extracts system development files from a pinned
container image. `MODULE.bazel` pins each image's platform manifest:

| Repository | Used by | Image | Platform manifest |
| --- | --- | --- | --- |
| `jetson_jp62_sysroot` | `--config=jetson_jp62` | `stereolabs/zed:5.2-runtime-l4t-r36.4` (arm64) | `sha256:6d1a76e8f9b9c5e1b2430b392bbb61cfe58814044be3fd77aae0577a92ddaa41` |
| `jetson_jp72_sysroot` | `--config=jetson_jp72` | `stereolabs/zed:5.6-runtime-l4t-r39.2` (arm64) | `sha256:47b1885ed7c38b86672be4436f18a01b58e001e396e8078031b5927ed866f3ed` |
| `manylinux_2_28_sysroot` | `//python:wheel` | `library/buildpack-deps:buster` (amd64) | `sha256:80e1ad5c0078c468f68fee567af03a7774cf6768447c62e515f1cbe7c2f01c93` |

```sh
bazelisk build @jetson_jp62_sysroot//sysroot:sysroot @jetson_jp72_sysroot//sysroot:sysroot @manylinux_2_28_sysroot//sysroot:sysroot
bazelisk test //toolchains/sysroot:prepare_sysroot_test
```

Fetching uses `rules_oci` and Bazel's downloader. A checksum-pinned umoci 0.6.0
unpacks the image with rootless OCI layer and whiteout handling. No Docker daemon,
container execution, ARM64 emulation, or system package installation is required.
Preparation runs on Linux x86_64 using the existing pinned Python runtime.

umoci unpacks only OCI images. An image published with a Docker v2 manifest
(every Debian 10 image with the development packages, including
`buildpack-deps:buster`) is unpacked from an OCI copy of its manifest, written
into a temporary layout: Docker v2 and OCI manifests differ only in the media
types of the manifest, the configuration and the layers, so the copy rewrites
those and links the layer blobs unchanged.

The initial fetch downloads approximately 5.72 GB (JetPack 6.2), 11.38 GB
(JetPack 7.2) or 0.31 GB (Debian 10) of compressed image layers and temporarily
unpacks the full filesystem. The resulting sysroots are approximately 89 MiB,
123 MiB and 81 MiB. Image fetching and preparation are lazy: native targets do
not depend on these repositories, and each configuration fetches only its own.

The target is taken from the image configuration's architecture: `arm64`
(`aarch64-linux-gnu`, `lib/ld-linux-aarch64.so.1`) or `amd64`
(`x86_64-linux-gnu`, `lib64/ld-linux-x86-64.so.2`). Every selected package and
every ELF file must match it.

Only headers and libraries owned by the explicitly selected system packages are
materialized. Symbolic links are resolved within the image's filesystem and their
file contents copied, so no output link can resolve against the worker's root.
On merged-`/usr` images, packages own their libraries under `/usr/lib` while
linker scripts reference them through `/lib`; such linker script inputs are
copied to their `/lib` paths as well. CUDA and unrelated image libraries are
excluded. Inside the sysroot, package copyright files are retained under
`usr/share/doc/<package>/copyright`, along with the image's standard license
texts under `usr/share/common-licenses/`. These paths preserve the references in
the original copyright notices.

`@<repository>//sysroot:SOURCES.md` links each binary package to the exact
source package version of the image's distribution, chosen by its os-release
`ID`: Launchpad for Ubuntu, snapshot.debian.org for Debian. Each source page
provides the source archives, the distribution's patches and packaging, and
`.dsc` checksums. Source names and versions come from the pinned image's dpkg
database, including explicit source versions that differ from binary versions.
No additional network access is needed to generate these links. When
redistributing a sysroot, retain this documentation and ensure corresponding
sources remain available; the generated links do not archive the sources.

The GCC version whose headers, startup objects and libraries are validated is
taken from the selected `libstdc++-<version>-dev` package. Preparation fails on
missing packages or files, wrong architectures, escaping or broken links,
missing startup objects/runtime libraries, or unresolved linker script inputs.
Absolute library paths in linker scripts remain target paths, resolved by the
linker through its sysroot. An incomplete source image requires review before
adding packages or changing its source.

## Validated baselines

### JetPack 6.2

The image reports Ubuntu 22.04.3 LTS. Its selected ARM64 packages are:

| Package | Version |
| --- | --- |
| libc6, libc6-dev | 2.35-0ubuntu3.8 |
| libgcc-11-dev, libstdc++-11-dev | 11.4.0-1ubuntu1~22.04 |
| libgcc-s1, libstdc++6 | 12.3.0-1ubuntu1~22.04 |
| linux-libc-dev | 5.15.0-124.134 |

The libc runtime contains symbol versions through `GLIBC_2.35`; libstdc++
contains versions through `GLIBCXX_3.4.30` and `CXXABI_1.3.13`.

### JetPack 7.2

The image reports Ubuntu 24.04.5 LTS. Its selected ARM64 packages are:

| Package | Version |
| --- | --- |
| libc6, libc6-dev | 2.39-0ubuntu8.12 |
| libgcc-13-dev, libstdc++-13-dev | 13.3.0-6ubuntu2~24.04.1 |
| libgcc-s1, libstdc++6 | 14.2.0-4ubuntu2~24.04.1 |
| linux-libc-dev | 6.8.0-149.149 |

The libc runtime contains symbol versions through `GLIBC_2.39`; libstdc++
contains versions through `GLIBCXX_3.4.33` and `CXXABI_1.3.15`.

### manylinux_2_28 (Debian 10)

The image reports Debian GNU/Linux 10 (buster). Its selected AMD64 packages
are:

| Package | Version |
| --- | --- |
| libc6, libc6-dev | 2.28-10+deb10u3 |
| libgcc-8-dev, libstdc++-8-dev, libstdc++6 | 8.3.0-6 |
| libgcc1 | 1:8.3.0-6 |
| linux-libc-dev | 4.19.304-1 |

The libc runtime contains symbol versions through `GLIBC_2.28`; libstdc++
contains versions through `GLIBCXX_3.4.25` and `CXXABI_1.3.11`.

These maxima describe each sysroot's available runtime baseline, not the minimum
requirements of every binary built against it. Inspect each final binary's
version requirements when assessing deployment compatibility.

`@<repository>//:abi.json` records the source manifest, OS release, selected
binary and source package versions, validated ELF count, and runtime
symbol-version maxima. `@<repository>//sysroot:sysroot` declares the headers
and libraries as Bazel inputs; its package directory is the sysroot root for
the matching C++ toolchain.
