"""Shared-scale V packing and H3 setup for stationary INT8 PV."""
import torch
import triton

from turbodiffusion.h3.sparse.pv_int8 import (
    _channel_max_partials,
    _channel_max_reduce,
    _pack_values,
    pack_values_shared as pack_values,
    prepare_int8,
)


def prepare(q, k, v, mask):
    return prepare_int8(q, k, v, mask, value_packer=pack_values)


def pack_paired_values(v):
    return pack_values(v, paired=True)


def prepare_paired(q, k, v, mask):
    return prepare_int8(q, k, v, mask, value_packer=pack_paired_values)
