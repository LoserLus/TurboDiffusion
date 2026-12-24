"""Build isolated H3 sparse attention variants from the deployed kernel source."""

import argparse
from pathlib import Path


VARIANTS = (
    "pv-pair", "split-lds", "early-key", "compact-qk", "pv-k-overlap",
    "early-prob-pack", "tail52", "pack-tail52",
)


def overlap_inside_shared_tile(source: str) -> str:
    # Packed V occupies 16 KiB in j-major order. The first two PV fragments
    # consume the 8 KiB prefix, which is exactly the next packed K tile.
    result = source.replace(
        "    constexpr int kKeyTileBytes = kKeys * kBytes;",
        "    constexpr bool kNextKeyInPv = ReuseKvLds && HalfPv;\n"
        "    constexpr int kKeyTileBytes = kKeys * kBytes;",
    )
    marker = """        if constexpr (ReuseKvLds) {
            copy_packed_head_to_lds<kKeyTileBytes, kWorkgroup>(
                k, keys, tid, start * kBytes, padded_blocks * kKeyTileBytes);
"""
    assert result.count(marker) == 1
    result = result.replace(
        marker,
        """        if constexpr (ReuseKvLds) {
            if (!kNextKeyInPv || block == 0) {
                copy_packed_head_to_lds<kKeyTileBytes, kWorkgroup>(
                    k, keys, tid, start * kBytes, padded_blocks * kKeyTileBytes);
            }
""",
    )
    marker = "        if constexpr (kNeedsLds) __syncthreads();\n\n        if constexpr (kEarlyKey)"
    assert result.count(marker) == 1
    result = result.replace(
        marker,
        """        if constexpr (kNeedsLds) {
            if (!kNextKeyInPv || block == 0) __syncthreads();
        }

        if constexpr (kEarlyKey)""",
    )
    marker = """                    }
                }
            }
        }
        if constexpr (Prefetch == kNoPrefetch) {
"""
    assert result.count(marker) == 1
    result = result.replace(
        marker,
        """                    }
                    if constexpr (kNextKeyInPv) {
                        static_assert(ValueChunk == kValueFragments && kKeyFragments == 4);
                        static_assert(kKeyTileBytes * 2 == kValueTileBytes);
                        if (j == 1 && block + 1 < nblocks) {
                            __syncthreads();
                            const int next_start = offsets[block + 1];
                            copy_packed_head_to_lds<kKeyTileBytes, kWorkgroup>(
                                k, keys, tid, next_start * kBytes, padded_blocks * kKeyTileBytes);
                        }
                    }
                }
            }
        }
        if constexpr (Prefetch == kNoPrefetch) {
""",
    )
    return result


def pack_probabilities_early(source: str) -> str:
    marker = "template<bool KeepTerms = false, int Queries, typename Output>"
    assert source.count(marker) == 1
    source = source.replace(marker, "template<bool KeepTerms = false, bool PackHalf = false, int Queries, typename Output>")
    marker = """            if constexpr (KeepTerms) probability[r][j] = p[r];
            else probability[r][j] = pack_probability<true,false,true>(p[r]);"""
    assert source.count(marker) == 1
    source = source.replace(
        marker,
        """            if constexpr (KeepTerms) probability[r][j] = p[r];
            else if constexpr (PackHalf) probability[r][j] = pack_fp16_probability(p[r]);
            else probability[r][j] = pack_probability<true,false,true>(p[r]);""",
    )
    marker = "adaptive_probabilities<true>(scores, anchor, terms, FloatPair{})"
    assert source.count(marker) == 2
    source = source.replace(marker, "adaptive_probabilities<false, true>(scores, anchor, probability, FloatPair{})")
    marker = "                Fragment terms[kQueriesPerWave][kKeyFragments];\n"
    assert source.count(marker) == 1
    source = source.replace(marker, "")
    start = source.index("                // Keep the FP32 terms until the screen and any replay finish.")
    end = source.index("                local_denom = add_pair(local_denom, block_sum);", start)
    return source[:start] + source[end:]


def transform(source: str, variant: str) -> str:
    if variant == "early-prob-pack":
        return pack_probabilities_early(source)
    if variant == "pack-tail52":
        return transform(pack_probabilities_early(source), "tail52")
    start = source.index("template<int GuardMode = 0, int AdaptivePolicy = 0>")
    end = source.index("template<int GuardMode, int AdaptivePolicy>", start)
    launch = source[start:end]
    if variant == "pv-pair":
        marker = "(GuardMode == 1 ? kStationarySoftmax | kPackedLocalDenom : kPackedLogitShift);"
        assert launch.count(marker) == 1
        launch = launch.replace(marker, marker[:-1] + " | (GuardMode == 1 ? kReadValuePairs : 0);")
    elif variant == "compact-qk":
        marker = "constexpr bool compact_dots = AdaptivePolicy != 2;"
        assert launch.count(marker) == 1
        launch = launch.replace(marker, "constexpr bool compact_dots = true;")
    elif variant == "pv-k-overlap":
        assert launch.count("compact_dots,4,") == 5
        launch = launch.replace("compact_dots,4,", "compact_dots,(GuardMode == 1 ? 8 : 4),")
    elif variant == "tail52":
        branch = launch.index("    } else if (tail) {")
        end_branch = launch.index("    } else {", branch + len("    } else if (tail) {"))
        general_tail = launch[branch:end_branch]
        assert general_tail.count("tune,kWidth,0,true,") == 1
        exact_tail = general_tail.replace("if (tail)", "if (GuardMode == 1 && tail == 52)")
        exact_tail = exact_tail.replace("tune,kWidth,0,true,", "tune,kWidth,52,true,")
        launch = launch[:branch] + exact_tail + launch[branch:]
    else:
        insertion = "constexpr bool half_pv = GuardMode == 1;"
        assert launch.count(insertion) == 1
        launch = launch.replace(insertion, insertion + "\n    constexpr bool reuse_kv = GuardMode != 1;")
        assert launch.count(",true,1,half_pv,GuardMode,AdaptivePolicy>") == 5
        launch = launch.replace(
            ",true,1,half_pv,GuardMode,AdaptivePolicy>",
            ",reuse_kv,1,half_pv,GuardMode,AdaptivePolicy>",
        )
        if variant == "early-key":
            marker = "constexpr int direct = kDirectKey | kDirectValue;"
            assert launch.count(marker) == 1
            launch = launch.replace(
                marker,
                "constexpr int direct = kDirectKey | kDirectValue | (GuardMode == 1 ? kOverlapDirectKey : 0);",
            )
    result = source[:start] + launch + source[end:]
    return overlap_inside_shared_tile(result) if variant == "pv-k-overlap" else result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("variants", nargs="*", choices=VARIANTS)
    args = parser.parse_args()
    source = args.source.read_text()
    args.directory.mkdir(parents=True, exist_ok=True)
    for variant in args.variants or VARIANTS:
        (args.directory / f"{variant}.cu").write_text(transform(source, variant))


if __name__ == "__main__":
    main()
