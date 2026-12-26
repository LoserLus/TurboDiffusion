"""Create a TU from the pinned Humming gfx936 kernel, preserving MMAC and load scheduling."""
import hashlib
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
path = root.parent / 'tune/humming-das/humming/csrc/hip/w8a8_n32.cu'
data = path.read_bytes()
if hashlib.sha256(data).hexdigest() != '2311c2e6201a09f40bb97a3db276c12d922e607fa16cd14de657aa8243730112':
    raise ValueError('Unknown Humming source, inspect its epilogues before rebuilding')
s = data.decode()
i = s.index('// Precondition (enforced by launcher): k >= 256')
j = s.index('template <int FMT, typename Out, int N_WAVES, int M_TILES', i)
k = s.index('  const int raw_col = bx * BN + wave * (N_PER_WAVE * 32);', j)
t = s.rindex('    const bool is_sb_aligned', i, j)
bk128 = s[i:t].replace('bool later = false)', 'const hip_bfloat16* bias, bool later)') + """
    __builtin_amdgcn_sched_barrier(0);
    w8_drain_bk128_pipe<FMT, 1>(read_base + 16384u, packed[1], acc, a_buf);
  }
  static_assert(FMT == 0 && SCALE_FIRST && !ENABLE_BAL112);
  vae_bias_store(acc, sa_ptr, sb_ptr, bias, c_ptr, m_start, m_valid, col_base, n, row, cg);
}
"""
bk64 = s[j:k].replace('int row_step = 1)', 'const hip_bfloat16* bias, int row_step = 1)') + """
  static_assert(FMT == 0 && SCALE_FIRST && M_TILES == 8 && N_PER_WAVE == 2 && ACTIVE_M == 8);
  vae_bias_store(acc, sa_ptr, sb_ptr, bias, c_ptr, m_start, m_valid, bx * BN + wave * 64, n, row, cg);
}
"""
Path(sys.argv[1]).write_text('\n'.join([s[:i], (root/'store.cuh').read_text(), bk128, bk64,
                                       (root/'launch.cuh').read_text()]))
