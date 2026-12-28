"""CPU contract tests for the opt-in resident SP8 DTK adapter."""
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import torch

from turbodiffusion.h3.request import dtk_native


class NativeTopKTest(unittest.TestCase):
    def test_flag_is_explicit(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(dtk_native.enabled())
            os.environ['H3_SP8_DTK_NATIVE'] = '1'
            self.assertTrue(dtk_native.enabled())
            os.environ['H3_PORT_MASK'] = '1'
            with self.assertRaises(ValueError):
                dtk_native.enabled()
            os.environ['H3_SP8_DTK_NATIVE'] = 'yes'
            with self.assertRaises(ValueError):
                dtk_native.enabled()

    def test_reject_other_package_and_restore_path(self):
        with tempfile.TemporaryDirectory() as folder:
            package = Path(folder) / 'spas_sage_attn'
            package.mkdir()
            (package / '__init__.py').touch()
            shim = types.SimpleNamespace(__file__='other/spas_sage_attn/__init__.py')
            before = list(sys.path)
            with patch.dict(os.environ, H3_DTK_ROOT=folder), patch.dict(sys.modules, spas_sage_attn=shim):
                with self.assertRaisesRegex(ImportError, 'already imported'):
                    dtk_native.load()
            self.assertEqual(sys.path, before)

    def test_native_hnd_and_contiguous_ulysses_output(self):
        # The receive buffers store HND and expose non-contiguous NHD views.
        inputs = torch.randn(3, 7, 129, 128, dtype=torch.bfloat16)
        q, k, v = inputs.transpose(1, 2).unbind(0)

        def kernel(*args, **kwargs):
            self.assertEqual(kwargs, dict(topk=0.5, is_causal=False, tensor_layout='HND',
                                          output_dtype=torch.bfloat16, precision='int8'))
            for actual, original in zip(args, inputs):
                self.assertTrue(actual.is_contiguous())
                self.assertEqual(actual.data_ptr(), original.data_ptr())
                torch.testing.assert_close(actual, original.unsqueeze(0))
            return args[2]

        result = dtk_native.attention(kernel, q, k, v, 0.5)
        self.assertTrue(result.is_contiguous())
        torch.testing.assert_close(result, v)

    def test_fail_closed(self):
        x = torch.zeros(128, 7, 128, dtype=torch.bfloat16)
        op = Mock(return_value=x)
        for bad, ratio in [(x, 0.25), (x.float(), 0.5), (x[:, :6], 0.5)]:
            with self.assertRaises(ValueError):
                dtk_native.attention(op, bad, x, x, ratio)
        op.assert_not_called()
        with self.assertRaises(RuntimeError):
            dtk_native.attention(op, x, x, x, 0.5)
