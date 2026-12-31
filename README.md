# CPEnc — the block codec behind the Container File System

![license](https://img.shields.io/badge/license-GPL--3.0--only-blue)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25823236.svg)](https://doi.org/10.5281/zenodo.25823236)

Compress one block of data into a self-contained CPEnc stream, and get it back
byte for byte. No container, no filesystem, no daemon: memory in, memory out.

[libcfs](https://github.com/JX-LAB-ORG/libcfs), the Container File System (CFS),
uses it to give 8MB blocks random-access compression; it also works as a
standalone library.

## What it is / what it is not

**It is** a compressor built for structured or text-like data: numeric
tables, binary records, logs, source code, word streams and hex dumps. Per
block it picks one of several models — **Kraken-Lite (KL)** (3-Rep LZ +
sub-log2 offsets + 4-way Huffman), **adaptive SEG** (independently decodable
sub-blocks), **stride/delta + entropy coding**, and **HEX folding** — and
falls back to RAW when the pick does not pay, so the worst case is **no
compression**, never **corruption**.

**It is not** a general-purpose compressor. It is for "read one block at
random", not for "make the archive as small as possible".

Current v11 measurements (x86-64 test host, single-threaded, 512 KiB blocks
unless noted at order 2):

| Data | Ratio | Compress | Decompress |
|---|---:|---:|---:|
| text words, 512 KiB (`tw512`) | **5.76x** | **~830 MB/s** | **~1.55 GB/s** |
| source/code, 512 KiB (`csrc512`) | **3.24x** | **~411 MB/s** | **~1.36 GB/s** |
| structured numeric tables (16 MiB) | **519x** | **~650 MB/s** | **~1.0 GB/s** |
| f32 weights | **1.51x** | **~220 MB/s** | **~950 MB/s** |

Kraken-Lite trades some ratio for speed; raising its search effort with
`CPENC_KL_LEVEL=1` gives e.g. `tw512` **6.61x** at ~152 MB/s compress /
~2.1 GB/s decompress, `csrc512` **3.67x** at ~111 MB/s / ~1.3 GB/s. On the
larger `text64m` corpus the default level gives 4.17x, and `rep80` 10.55x.
The old BWT/REF/OCT models are gone in v11; blocks using them are no longer
decodable.

## Building

```sh
make            # cpenc.o / cpool.o / libcpool_hook.o
make test       # 9 suites
```

Needs C11, pthread and libm. x86-64 builds with `-march=x86-64-v2` by default;
the AVX2 kernel needs `make ARCHFLAGS=-march=x86-64-v3`. aarch64 builds with
`-march=armv8-a+simd`.

## Quick start

```c
#include "cpenc.h"

size_t cap = cpenc_max_compressed_size(n);
uint8_t *out = malloc(cap);
if (cpenc_compress(in, n, out, &cap, 2) != 0) { /* too small / error */ }
/* cap is now the compressed size */

size_t dl = n;                       /* capacity in, real size out */
if (cpenc_decompress(out, cap, back, &dl) != 0 || dl != n) { /* corrupt */ }
```

Link with one object plus libm: `cc app.c cpenc.o -lm` (add `-lpthread` on
older libc builds for the pthread_once/TLS helpers).

## API

```c
#include "cpenc.h"

size_t cap = cpenc_max_compressed_size(n);      /* upper bound, all overhead included */
int  cpenc_compress(src, n, dst, &cap, order);  /* 0 on success; cap returns real size */
int  cpenc_decompress(src, cap, dst, &n);       /* 0 on success; n: capacity in, real size out */
int  cpenc_decompress_range(src, cap, dst, dcap, orig_len, off, len);  /* decode one range */
```

- `order` (0–4): search effort for the plain stride/delta path. 0 is fastest,
  4 gives the best ratio; libcfs uses 2.
- The output buffer must be `cpenc_max_compressed_size(n)` bytes on input.
  That is a contract, not a hint: the encoder builds and measures candidate
  layouts before it picks one, so a buffer sized to "what the last run
  produced" can be refused with -1 even though the final stream would fit.
- **Blocks are independent**: decompressing block k needs no earlier block.
  That is where random access comes from.
- **Inside a block, segments are independent too.** Blocks of 1 MiB and up
  are split into independently decodable sub-blocks (512 KiB by default, or
  the target set by `cpenc_set_segment_size()`), each with its own header,
  tables and CRC. `cpenc_decompress_range()` decodes only the segments
  covering `[off, off+len)`, so a 4 KiB read costs one segment rather than
  the whole block.
- **PATCH blocks** (`cpenc_patch_append()` / `cpenc_patch_info()`): append
  derived byte-range patches without decompressing or re-encoding the
  immutable base block. Each patch entry has its own CRC-32, and both the
  full and range decoders handle PATCH blocks.
- **Integrity**: v8+ blocks carry a CRC-32 trailer over the original bytes;
  SEG sub-blocks carry their own; PATCH entries and wrapped base blocks carry
  their own. A mismatch is refused.
- **Deterministic**: the same input and the same `order` produce identical
  bytes (a test guards this).
- One block is capped at `CPENC_MAX_BLOCK` = 256 MiB; a decoder rejects
  anything larger.
- Optional hooks: `cpenc_set_parallel_hook()` (external task runner),
  `cpenc_set_alloc_hook()` (arena/THP allocator for large scratch), and
  `cpenc_scratch_trim()` (release the calling thread's cached scratch).
- `cpool.h` adds a three-tier block cache (Tier 0 hot RAM, Tier 1 compressed
  warm arena, Tier 2 disk/backend) with `cpool_read_range()`,
  `cpool_write_patch()`, `cpool_prefetch()` and `cpool_flush()`.

## Format

```
[12-byte header: magic u16 | version u8 | stride u8 | orig u32 | comp u32][payload][CRC-32 trailer (v8+)]
```

`stride` says which model this block used:

| stride | Name | Purpose |
|---|---|---|
| 0xFF | RAW | stored as-is (when compressing does not pay) |
| 0xFE | HEX | hex text → nibble folding |
| 0xFD | SEG | adaptive coalesced segmentation; each segment picks its own model |
| 0xF6 | KL | Kraken-Lite: 3-Rep LZ, sub-log2 offset buckets, 4-way Huffman |
| 0xF5 | PATCH | immutable base block + append-only derived range patches |
| 1–8 | stride | plain stride transpose + per-group delta/Huffman/entropy coding |

Within a group the encoder has several tags (constant, LUT, Huffman, run
length, constant plus exceptions, bit planes); the details are in the comments
in `cpenc.c`. **The decoder trusts no length in the header**: out-of-range
values, wraparound, nesting depth, segment count and PATCH entry bounds all
have limits, and the fuzzers exist to keep them honest.

## Testing

```sh
make test       # 9 suites: boundary sizes / round-trip / capacity / range / segment / RLE / cpool
```

The two fuzz sources in `test/` ask **different questions**, and both are
necessary:

- `fuzz_cpenc.c`: can a hostile stream be decoded safely (bounds, undefined
  behaviour)?
- `fuzz_roundtrip.c`: **does the encoder's own output decode?** That target
  has caught real bugs — an unaligned header write and the hex layer dropping
  case — neither of which a decode-side target can see even in principle.

Needs `compiler-rt` (`apk add compiler-rt`) when built with clang. ASan runs
on the Debian test servers; it cannot run under PRoot (the phone-side
development environment), where the local fuzz targets use UBSan plus
`PROT_NONE` guard pages instead.

## Known limits

- **No backward compatibility**: v11 removed BWT/BWT2/REF/REF2/OCT and their
  decoders. Old blocks using those strides are refused; keep a pre-v11
  decoder if old data must be read.
- **The hex layer has a hard gate**: it engages only at ≥90% hex characters,
  <1% foreign characters, and uniform case. A dump with `0x` prefixes usually
  does **not** take this path (the `x` counts as a foreign character).
- **KL is tuned for speed**: default level 0 trades ratio for very fast
  decode; `CPENC_KL_LEVEL=1` spends more encode time for a better ratio. It
  is not a replacement for xz/zstd on small text.
- **SEG is policy-driven**: `CPENC_SEG_SIZE` (default 512 KiB) and
  `cpenc_set_segment_size()` control the random-access/ratio trade-off;
  lower values reduce one-segment decode latency and can cost ratio.
- **The AVX2 kernel (`cpenc_avx2.h`)** only affects LUT-shaped stride/delta
  blocks; text, code and structured blocks in v11 use Kraken-Lite (KL) and
  adaptive SEG (0xFD) instead.
- **No encryption, no authentication**: blocks are checksummed (CRC-32), not
  authenticated.

## License

GNU General Public License v3.0 (`LICENSE`), with one **section 7(b)
additional term** (`NOTICE`): the copyright notice and the name "JX-LAB-ORG" must
be preserved with the program, and a derived work must keep it alongside the
notices for its own changes.

The same license as [libcfs](https://github.com/JX-LAB-ORG/libcfs); libcfs
links against cpenc, so the terms have to match.
