# Copyright 2025-2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Functions for vocabulary tiling (VT)"""

import functools

from flax import nnx

import jax
import jax.numpy as jnp
from maxtext.utils import max_logging
from maxtext.utils.sharding import (
    maybe_shard_with_name,
    create_sharding,
    get_logical_axis_rules,
    get_physical_spec_without_axes,
    FSDP_MESH_AXES,
)
from maxtext.common.common_types import ShardMode


# Logical axis of the flattened batch x sequence dimension that a vocab tile is cut from. Its
# logical-axis rule decides which mesh axes hold a tile's rows.
TILE_ROWS_LOGICAL_AXIS = "activation_embed_and_logits_batch_sequence"

# Fewer rows per device per tile means each scan iteration re-reads the whole output-head weight
# (lm_head + tied embedding: 2560 x 248320 x 4B = 2.54 GB for a 250k vocab) to produce only `rows`
# logits. One tile's GEMM takes `t_weight + rows * t_row`, so the re-read overhead relative to its
# compute is
#   overhead(rows) = t_weight / (rows * t_row)
#                  = (4 * emb * vocab / hbm_bytes_per_s) / (rows * 2 * emb * vocab / flops_per_s)
#                  = 2 * flops_per_s / (hbm_bytes_per_s * rows)
# On TPU 7x (one JAX device = one TensorCore: BF16 1.15e12 FLOP/s, HBM 3.69e12 B/s) that is
# 0.625 / rows: the weight read alone takes 62% of the compute time at 1 row and under 1% at 64.
# 64 thus caps the wasted lm_head GEMM time at about 1% on TPU 7x (1.75% on v6e, 0.5% on v5p; FP32
# compute at half the BF16 rate doubles these). Going lower buys smaller logits buffers
# (`rows x vocab x 4B`: 64 MB at 64 rows) at a growing per-tile cost. Soft warning only; the hard
# floor is 1 whole row per device per tile.
MIN_ROWS_PER_DEVICE_PER_TILE = 64

# Geometries already warned about in this process, so a re-trace does not spam the same line.
_LOW_ROWS_WARNED = set()


# Submodule names whose params are used by logits_from_hidden_states_for_vocab_tiling:
# the final norm, the LM-head dense, and the embedding table when logits are tied.
# vocab_tiling_nnx_loss splits these out as the only params the loss differentiates. Public so that
# callers whose model names its head differently (m3 uses `lm_head`) can extend the tuple.
OUTPUT_HEAD_PATH_KEYS = ("token_embedder", "shared_embedding", "decoder_norm", "logits_dense")


def _is_output_head_param_path(path, _value, path_keys=OUTPUT_HEAD_PATH_KEYS):
  """Filter for nnx.split: True when the param path belongs to the output head."""

  # JAX path entries differ by key type: DictKey uses .key, GetAttrKey uses .name
  # in newer Flax and .attr in older. Check all three so the filter survives
  # version upgrades.
  def _name(k):
    for attr in ("key", "attr", "name"):
      v = getattr(k, attr, None)
      if v is not None:
        return str(v)
    return str(k)

  keys = [_name(k) for k in path]
  return any(k in keys for k in path_keys)


def cross_entropy_with_integer_labels(logits, labels, z_loss=0.0):
  """Cross entropy for integer labels, plus the z-loss term and the term itself.

  Elementwise equal to one-hot `max_utils.cross_entropy_with_logits` without
  materializing a vocab-sized one-hot tensor.
  """
  logits_sum = jax.scipy.special.logsumexp(logits, axis=-1, keepdims=True)
  log_softmax = logits - logits_sum
  loss = -jnp.take_along_axis(log_softmax, jnp.expand_dims(labels, -1), axis=-1).squeeze(-1)
  loss = loss.astype(jnp.float32)  # one-hot targets promote the product to fp32
  log_z = jnp.squeeze(logits_sum, axis=-1)
  total_z_loss = z_loss * jax.lax.square(log_z)
  return loss + total_z_loss, total_z_loss


def rows_per_device_per_tile(mesh, hidden_shape, num_vocab_tiling):
  """Rows one device holds of one vocab tile, from the tile axis's live mesh axes.

  `hidden_shape` is the trace-time *logical* shape `[batch, seq, emb]`, not a per-device one:
  `train.py`'s `loss_fn` slices the data to `micro_batch_size_to_train_on = num_devices *
  per_device_batch_size`, so the traced batch spans every device. A tile holds
  `batch * seq // num_vocab_tiling` logical rows, cut from the flattened `[batch, seq]` rows that lie
  on `TILE_ROWS_LOGICAL_AXIS`; the mesh axes its logical-axis rule maps them to (size-1 axes dropped
  by `create_sharding`) split every tile. So
  `rows = per_device_batch_size * seq / num_vocab_tiling * num_devices / (product of the live axes)`,
  a replication factor that is 1 only when every device sits on a live tile axis. This is the same
  spec the loss constrains the reshaped tiles with, computed on host from static shapes only.

  Args:
    mesh: The model's device mesh.
    hidden_shape: Static logical `[batch, seq, emb]` shape of the traced hidden states.
    num_vocab_tiling: Number of vocab tiles.

  Returns:
    `(rows_per_device_per_tile, tile_rows, live_axes)`, `live_axes` being `((axis, size), ...)`.
  """
  batch_size, seq_len = hidden_shape[:2]
  tile_rows = (batch_size * seq_len) // num_vocab_tiling
  tile_spec = create_sharding(mesh, (None, TILE_ROWS_LOGICAL_AXIS)).spec
  axis_names = tile_spec[1] if tile_spec[1] is not None else ()
  axis_names = (axis_names,) if isinstance(axis_names, str) else tuple(axis_names)
  live_axes = tuple((axis, mesh.shape[axis]) for axis in axis_names if mesh.shape[axis] > 1)
  shard_size = 1
  for _, size in live_axes:
    shard_size *= size
  rows = tile_rows // shard_size
  if tile_rows % shard_size != 0 or rows < 1:
    fix = (
        "Lower `num_vocab_tiling`, raise `per_device_batch_size`, or resize the mesh so each device"
        " holds a whole number of tile rows"
    )
    raise ValueError(
        f"num_vocab_tiling={num_vocab_tiling} cuts hidden states of shape"
        f" {tuple(hidden_shape)} into {tile_rows} rows per tile, which mesh axes {live_axes} (mesh"
        f" {dict(mesh.shape)}) cannot split into >= 1 whole row per device (got"
        f" {tile_rows}/{shard_size} rows per device). {fix}."
    )
  return rows, tile_rows, live_axes


def _check_tile_geometry(mesh, hidden_shape, num_vocab_tiling):
  """Fail-fast mesh and tile-geometry contract of the tiled loss; warns once on inefficient tiling.

  `hidden_shape` is the trace-time logical shape (`num_devices * per_device_batch_size, seq, emb`),
  so the `rows` this checks and reports are per device: the logical tile rows divided by the product
  of the live tile axes (see `rows_per_device_per_tile`). Runs on the host while tracing, before any
  device computation.
  """
  if mesh is None:
    raise ValueError(
        "vocabulary tiling needs the driver's device mesh: the model holds `mesh=None`, so tile rows"
        " cannot be placed. Construct it inside the driver's mesh (`create_model(cfg, mesh=mesh)`,"
        " as `train.py` does) or set `num_vocab_tiling=1`."
    )
  if (hidden_shape[0] * hidden_shape[1]) % num_vocab_tiling != 0:
    raise ValueError(
        f"num_vocab_tiling={num_vocab_tiling} must divide batch*seq ="
        f" {hidden_shape[0] * hidden_shape[1]} of hidden states of shape {tuple(hidden_shape)}."
    )
  rows, tile_rows, live_axes = rows_per_device_per_tile(mesh, hidden_shape, num_vocab_tiling)
  # Emitted on the host while tracing (before compile), never from the device program; deduplicated
  # per geometry so retracing an identical step does not repeat it.
  geometry_key = (rows, tile_rows, num_vocab_tiling, tuple(sorted(live_axes)))
  if rows < MIN_ROWS_PER_DEVICE_PER_TILE and geometry_key not in _LOW_ROWS_WARNED:
    _LOW_ROWS_WARNED.add(geometry_key)
    max_logging.warning(
        f"num_vocab_tiling={num_vocab_tiling} leaves only {rows} row(s) per device per tile"
        f" ({tile_rows} rows per tile over mesh axes {live_axes}), below"
        f" MIN_ROWS_PER_DEVICE_PER_TILE={MIN_ROWS_PER_DEVICE_PER_TILE}: each tile re-reads the whole"
        " output-head weight for very few rows. Consider a smaller `num_vocab_tiling`."
    )
  return rows


def vocab_tiling_nnx_loss(
    model, hidden_states, data, config, is_train, head_path_keys=None, logits_dtype=None, *, z_loss_multiplier: float
):
  """Computes cross-entropy loss with vocab tiling for NNX models.

  A `custom_vjp` runs the loss in
  vocab chunks via `jax.lax.scan` so the backward only holds one chunk's logits
  at a time, matching the Linen path's memory profile. `nnx.split` separates the
  output-head params (which the loss differentiates) from everything else; the
  rest of the model is passed through but not differentiated, so the scan's
  residuals stay small.

  Args:
    model: NNX model exposing ``logits_from_hidden_states_for_vocab_tiling`` and a `mesh`.
    hidden_states: Final hidden states from the decoder.
    data: Dict with ``targets`` and ``targets_segmentation``.
    config: Model and training config.
    is_train: Whether the model is in training mode.
    head_path_keys: Optional override of `OUTPUT_HEAD_PATH_KEYS` for `nnx.split`;
      m3 models pass a set that also covers their `lm_head` module.
    logits_dtype: Optional dtype cast of each chunk's logits before CE; m3
      passes float32 to match `cross_entropy_loss`'s fp32 log_softmax.
    z_loss_multiplier: Required coefficient of the z-loss folded into the loss; the only source
      of that coefficient. Nothing is read from `config` for it, so a caller cannot silently get 0.

  Returns:
    A tuple ``(total_loss, total_z_loss)``, both masked sums over chunks.
  """
  labels = data["targets"]
  segmentation = data["targets_segmentation"]
  deterministic = not config.enable_dropout if is_train else True
  model_mode = "train"
  _check_tile_geometry(model.mesh, tuple(hidden_states.shape), config.num_vocab_tiling)

  hidden_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch", "activation_length", "activation_embed"),
  )
  label_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch", "activation_length"),
  )
  reshaped_hidden_spec = create_sharding(
      model.mesh,
      ("num_tile", "activation_embed_and_logits_batch_sequence", "activation_embed"),
  )
  reshaped_data_spec = create_sharding(
      model.mesh,
      ("num_tile", "activation_embed_and_logits_batch_sequence"),
  )
  chunked_hidden_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch_sequence", "activation_embed"),
  )
  chunked_data_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch_sequence",),
  )
  chunked_logits_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch_sequence", "activation_vocab"),
  )

  _maybe_shard_with_name = functools.partial(
      maybe_shard_with_name,
      shard_mode=config.shard_mode,
      debug_sharding=config.debug_sharding,
  )

  def _reshape(inputs, out_shape, out_sharding):
    reshape_out_sharding = out_sharding if config.shard_mode == ShardMode.EXPLICIT else None
    inputs = jax.lax.reshape(inputs, out_shape, out_sharding=reshape_out_sharding)
    return _maybe_shard_with_name(inputs, out_sharding)

  hidden_states = _maybe_shard_with_name(hidden_states, hidden_spec)
  labels = _maybe_shard_with_name(labels, label_spec)
  segmentation = _maybe_shard_with_name(segmentation, label_spec)

  # head_params is what the loss differentiates; other_params (transformer layers) and
  # rest (rngs) are passed through the custom_vjp but not differentiated. They go through
  # as primals rather than closure captures: capturing them leaks tracers across the
  # custom_vjp + lax.scan boundary, which fails for tied embeddings.
  output_head_filter = (
      _is_output_head_param_path
      if head_path_keys is None
      else functools.partial(_is_output_head_param_path, path_keys=tuple(head_path_keys))
  )
  graphdef, head_params, other_params, rest = nnx.split(model, output_head_filter, nnx.Param, ...)

  if config.vocab_tiling_ag_once:
    # all gather the output head over the embed-sharding axes; doing it before
    # the custom_vjp lets the backward reuse the gathered table instead of
    # re-gathering it for every chunk
    head_physical_spec = get_physical_spec_without_axes(
        nnx.get_partition_spec(head_params),
        model.mesh,
        FSDP_MESH_AXES + ("context", "context_usp_ulysses", "expert"),
        get_logical_axis_rules(),
    )
    head_params = maybe_shard_with_name(head_params, head_physical_spec, shard_mode=config.shard_mode)

  head_dtypes = jax.tree_util.tree_map(lambda x: x.dtype, head_params)

  def _logits_for_chunk(chunk_head_params, chunk_other_params, chunk_rest, hidden_chunk):
    local_model = nnx.merge(graphdef, chunk_head_params, chunk_other_params, chunk_rest, copy=True)
    chunk_logits = local_model.logits_from_hidden_states_for_vocab_tiling(hidden_chunk, deterministic, model_mode)
    if logits_dtype is not None:
      chunk_logits = chunk_logits.astype(logits_dtype)
    return _maybe_shard_with_name(chunk_logits, chunked_logits_spec)

  def _prepare_chunks(hidden_states, labels, segmentation):
    batch_size, seq_len, emb_dim = hidden_states.shape
    # Divisibility was checked on the host in `_check_tile_geometry` before any device work.
    vocab_tile_size = (batch_size * seq_len) // config.num_vocab_tiling

    reshaped_hidden_states = _reshape(
        hidden_states,
        (config.num_vocab_tiling, vocab_tile_size, emb_dim),
        reshaped_hidden_spec,
    )
    reshaped_labels = _reshape(labels, (config.num_vocab_tiling, vocab_tile_size), reshaped_data_spec)
    reshaped_segmentation = _reshape(
        segmentation,
        (config.num_vocab_tiling, vocab_tile_size),
        reshaped_data_spec,
    )
    return (
        reshaped_hidden_states,
        reshaped_labels,
        reshaped_segmentation,
        batch_size,
        seq_len,
        emb_dim,
    )

  def _single_chunk_loss_fn(
      input_head_params,
      input_other_params,
      input_rest,
      input_hidden_chunk,
      input_label_chunk,
      input_segmentation_chunk,
  ):
    chunk_logits = _logits_for_chunk(input_head_params, input_other_params, input_rest, input_hidden_chunk)
    # Integer labels avoid a vocab-sized one-hot chunk in the custom_vjp gradient.
    chunk_xent, chunk_z_loss = cross_entropy_with_integer_labels(
        chunk_logits, input_label_chunk, z_loss=z_loss_multiplier
    )
    mask = input_segmentation_chunk != 0
    masked_xent = jnp.sum(chunk_xent * mask)
    masked_z_loss = jnp.sum(chunk_z_loss * mask)
    return masked_xent, masked_z_loss

  @jax.custom_vjp
  def chunked_cross_entropy_loss(
      chunk_head_params,
      chunk_other_params,
      chunk_rest,
      hidden_states,
      labels,
      segmentation,
  ):
    reshaped_hidden_states, reshaped_labels, reshaped_segmentation, _, _, _ = _prepare_chunks(
        hidden_states, labels, segmentation
    )

    def _fwd_scan_body(accumulators, chunk_data):
      loss_accumulator, z_loss_accumulator = accumulators
      hidden_chunk, label_chunk, segmentation_chunk = chunk_data
      hidden_chunk = _maybe_shard_with_name(hidden_chunk, chunked_hidden_spec)
      label_chunk = _maybe_shard_with_name(label_chunk, chunked_data_spec)
      segmentation_chunk = _maybe_shard_with_name(segmentation_chunk, chunked_data_spec)

      masked_xent, masked_z_loss = _single_chunk_loss_fn(
          chunk_head_params,
          chunk_other_params,
          chunk_rest,
          hidden_chunk,
          label_chunk,
          segmentation_chunk,
      )
      return (loss_accumulator + masked_xent, z_loss_accumulator + masked_z_loss), None

    # Always accumulate in fp32 — `cross_entropy_with_logits` returns fp32 regardless of
    # logits dtype, and a bf16 carry would mismatch the body output type under lax.scan.
    initial_acc = (jnp.zeros((), dtype=jnp.float32), jnp.zeros((), dtype=jnp.float32))
    (total_loss, total_z_loss), _ = jax.lax.scan(
        _fwd_scan_body, initial_acc, (reshaped_hidden_states, reshaped_labels, reshaped_segmentation)
    )
    return total_loss, total_z_loss

  def _chunked_cross_entropy_loss_fwd(
      chunk_head_params,
      chunk_other_params,
      chunk_rest,
      hidden_states,
      labels,
      segmentation,
  ):
    (
        reshaped_hidden_states,
        reshaped_labels,
        reshaped_segmentation,
        batch_size,
        seq_len,
        emb_dim,
    ) = _prepare_chunks(hidden_states, labels, segmentation)

    def _fwd_and_bwd_scan_body(accumulators, chunk_data):
      loss_accumulator, z_loss_accumulator, grad_head_acc = accumulators
      hidden_chunk, label_chunk, segmentation_chunk = chunk_data
      hidden_chunk = _maybe_shard_with_name(hidden_chunk, chunked_hidden_spec)
      label_chunk = _maybe_shard_with_name(label_chunk, chunked_data_spec)
      segmentation_chunk = _maybe_shard_with_name(segmentation_chunk, chunked_data_spec)

      # pylint: disable=unnecessary-lambda-assignment
      loss_fn_for_vg = lambda p, h: _single_chunk_loss_fn(
          p, chunk_other_params, chunk_rest, h, label_chunk, segmentation_chunk
      )
      (masked_xent, masked_z_loss), (grad_head_update, grad_hidden_chunk) = jax.value_and_grad(
          loss_fn_for_vg, argnums=(0, 1), has_aux=True
      )(chunk_head_params, hidden_chunk)
      grad_hidden_chunk = _maybe_shard_with_name(grad_hidden_chunk, chunked_hidden_spec)
      grad_head_acc = jax.tree_util.tree_map(
          lambda acc, update: acc + update.astype(jnp.float32), grad_head_acc, grad_head_update
      )

      return (loss_accumulator + masked_xent, z_loss_accumulator + masked_z_loss, grad_head_acc), grad_hidden_chunk

    # Accumulate loss, z_loss, and unnormalized head gradients in fp32 across chunks before
    # scaling by loss_cotangent (1 / total_weights) in _chunked_cross_entropy_loss_bwd.
    initial_grad_head = jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, dtype=jnp.float32), chunk_head_params)
    initial_acc = (jnp.zeros((), dtype=jnp.float32), jnp.zeros((), dtype=jnp.float32), initial_grad_head)
    (total_loss, total_z_loss, grad_head), grad_reshaped_hidden_states = jax.lax.scan(
        _fwd_and_bwd_scan_body,
        initial_acc,
        (reshaped_hidden_states, reshaped_labels, reshaped_segmentation),
    )
    grad_reshaped_hidden_states = _maybe_shard_with_name(grad_reshaped_hidden_states, reshaped_hidden_spec)
    residuals = (
        grad_head,
        grad_reshaped_hidden_states,
        chunk_other_params,
        chunk_rest,
        batch_size,
        seq_len,
        emb_dim,
    )
    return (total_loss, total_z_loss), residuals

  def _chunked_cross_entropy_loss_bwd(residuals, cotangents):
    # z_loss is folded into the xent loss inside cross_entropy_with_logits.
    loss_cotangent, _ = cotangents

    (
        grad_head,
        grad_reshaped_hidden_states,
        chunk_other_params,
        chunk_rest,
        batch_size,
        seq_len,
        emb_dim,
    ) = residuals

    grad_head = jax.tree_util.tree_map(lambda g, dt: (g * loss_cotangent).astype(dt), grad_head, head_dtypes)
    grad_reshaped_hidden_states = (grad_reshaped_hidden_states.astype(jnp.float32) * loss_cotangent).astype(
        grad_reshaped_hidden_states.dtype
    )
    grad_reshaped_hidden_states = _reshape(grad_reshaped_hidden_states, (batch_size, seq_len, emb_dim), hidden_spec)

    # Return explicit zeros for other_params and rest, not None. With None, JAX builds
    # the zero cotangents with the wrong layer-axis order for scanned params, and the
    # AOT trace fails the cotangent shape check.
    grad_other = jax.tree_util.tree_map(jnp.zeros_like, chunk_other_params)
    grad_rest = jax.tree_util.tree_map(jnp.zeros_like, chunk_rest)
    return (
        grad_head,
        grad_other,
        grad_rest,
        grad_reshaped_hidden_states,
        None,
        None,
    )

  chunked_cross_entropy_loss.defvjp(_chunked_cross_entropy_loss_fwd, _chunked_cross_entropy_loss_bwd)

  total_loss, total_z_loss = chunked_cross_entropy_loss(
      head_params, other_params, rest, hidden_states, labels, segmentation
  )
  return total_loss, total_z_loss
