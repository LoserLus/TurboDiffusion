# Dense attention source notice

This is an internal TurboH3 port for inference on gfx936. It is scoped to 2 × 2805 × 32 × 64 BF16 tensors in NHD order, with V a view of [B,S,H,3,D] and Q/K contiguous. The output uses the BF16 rounding convention of the installed DTK 2604 wheel. It includes the finite-output cleanup used by TurboH3.

* The dim64 prefetch device body and its supporting headers in `src` are derived from Hygon flash-attention-cutlass, commit `3e8ac71b0bfae3dd80eae693c7d4859b34f84453`, under `csrc/flash_attn_cutlass/src`. The BSD license and attribution are included under `licenses`.
* HUTE/HYTLASS header dependencies in `include` are from the pinned CUTLASS submodule at `8ce236f490a52c7a6822ca24c9ce90e8351082b1`. See the accompanying license under `licenses/csrc/cutlass` and the source header notices.
* The port extracts the forward-only 16×64 dim64 prefetch path, uses HIP includes, removes framework-specific RNG plumbing, empty-sequence handling and the unused LSE store, sets the number of K tiles to 44, and implements compatible BF16 rounding and output cleanup. The launcher specializes shape, scale, strides, tile sizes and workgroup order. No library binary is redistributed.
* The byte-level check is specific to the target wheel and compiler. Run qualification on the target system. Keep native SDPA enabled when reproducing a different wheel's semantics.
