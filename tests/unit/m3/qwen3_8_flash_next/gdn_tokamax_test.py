# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""gdn_kernel='tokamax_gdn' (vendored Tokamax gated_delta_net, Pallas interpret mode) vs the float32 JAX GDN.

Run with PALLAS_INTERPRET=1 on CPU. Checks the output and the gradients of q, k, v, g and the beta logits, unpacked
and packed (documents, an inner padding run that continues a document, tail padding), with GQA.
"""

import os

os.environ.setdefault("PALLAS_INTERPRET", "1")

from absl.testing import absltest  # pylint: disable=g-import-not-at-top,wrong-import-position
from absl.testing import parameterized  # pylint: disable=g-import-not-at-top,wrong-import-position
import jax  # pylint: disable=g-import-not-at-top,wrong-import-position
import jax.numpy as jnp  # pylint: disable=g-import-not-at-top,wrong-import-position
from maxtext.m3.models.qwen3_8_flash_next import modeling_qwen3_8_flash_next as m  # pylint: disable=g-import-not-at-top,wrong-import-position
import numpy as np  # pylint: disable=g-import-not-at-top,wrong-import-position


def _inputs(seed, b, s, h_k, h, d):
  ks = jax.random.split(jax.random.PRNGKey(seed), 7)
  q = jax.random.normal(ks[0], (b, s, h_k, d))
  k = jax.random.normal(ks[1], (b, s, h_k, d))
  v = jax.random.normal(ks[2], (b, s, h, d))
  beta_logits = jax.random.normal(ks[3], (b, s, h))
  rate = jnp.exp(jax.random.uniform(ks[4], (h,), minval=-3.0, maxval=1.0))
  g = -rate * jax.nn.softplus(jax.random.normal(ks[5], (b, s, h)))
  w = jax.random.normal(ks[6], (b, s, h, d))
  return q, k, v, g, beta_logits, w


def _segments(s):
  # Row 0: three documents with an inner padding run before the third; row 1: a document continued across an
  # inner padding run, then tail padding.
  r0 = np.concatenate([np.full(70, 1), np.full(50, 2), np.zeros(10), np.full(s - 130, 3)])
  r1 = np.concatenate([np.full(64, 5), np.zeros(5), np.full(s - 89, 5), np.zeros(20)])
  return jnp.asarray(np.stack([r0, r1]), jnp.int32)


def _rel_l2(a, r):
  a, r = np.asarray(a, np.float64), np.asarray(r, np.float64)
  return float(np.linalg.norm(a - r) / max(np.linalg.norm(r), 1e-30))


NAMES = ("out", "dq", "dk", "dv", "dg", "dbeta")


def rel_errors(seq, packed, precision, h_k=2, h=6, d=128, implementation="mosaic", chunk_size=64, mini_batch=None):
  """Returns {name: rel L2} of the tokamax_gdn path vs the float32 HIGHEST JAX reference."""
  b = 2
  q, k, v, g, bl, w = _inputs(seq + int(packed), b, seq, h_k, h, d)
  seg = _segments(seq) if packed else None

  def ref(q, k, v, g, bl):
    out = m.jax_chunk_gated_delta_rule(q, k, v, g, jax.nn.sigmoid(bl), chunk_size=64, segment_ids=seg)[0]
    return out

  def ker(q, k, v, g, bl):
    return m.tokamax_gdn_chunk_gated_delta_rule_m3(
        q,
        k,
        v,
        g,
        bl,
        chunk_size=chunk_size,
        segment_ids=seg,
        matmul_precision=precision,
        implementation=implementation,
        mini_batch=mini_batch,
    )

  def run(f):
    out, vjp = jax.vjp(f, q, k, v, g, bl)
    return (out,) + vjp(w.astype(out.dtype))

  r = jax.jit(lambda: run(ref))()
  o = jax.jit(lambda: run(ker))()
  return {n: _rel_l2(a, x) for n, a, x in zip(NAMES, o, r)}


class GdnTokamaxTest(parameterized.TestCase):

  @parameterized.product(packed=(False, True))
  def test_float32_matches_jax_reference(self, packed):
    errs = rel_errors(256, packed, "highest")
    for n, e in errs.items():
      self.assertLess(e, 1e-4, msg=f"{n}: {e}")

  @parameterized.product(packed=(False, True))
  def test_bfloat16_inputs_close_to_jax_reference(self, packed):
    errs = rel_errors(256, packed, "high")
    for n, e in errs.items():
      self.assertLess(e, 3e-2, msg=f"{n}: {e}")

  @parameterized.product(chunk_size=(32, 128))
  def test_packed_chunk_sizes(self, chunk_size):
    errs = rel_errors(256, True, "highest", chunk_size=chunk_size)
    for n, e in errs.items():
      self.assertLess(e, 1e-4, msg=f"{n}: {e}")

  def test_packed_mini_batch(self):
    errs = rel_errors(256, True, "highest", h_k=2, h=12, mini_batch=6)
    for n, e in errs.items():
      self.assertLess(e, 1e-4, msg=f"{n}: {e}")


class GdnShiftConvTest(parameterized.TestCase):

  def test_shift_conv_matches_gather_conv(self):
    from maxtext.m3.models.qwen3_8_flash_next import gdn_boundary  # pylint: disable=import-outside-toplevel

    s, c, kw = 256, 384, 4
    ks = jax.random.split(jax.random.PRNGKey(0), 3)
    # float32 operands: both paths accumulate in float32, so a bfloat16 dx would only measure its own rounding.
    x = jax.random.normal(ks[0], (2, s, c))
    wt = jax.random.normal(ks[1], (kw, 1, c))
    ct = jax.random.normal(ks[2], (2, s, c))
    seg = _segments(s).at[0, 60:62].set(7)  # a 2-token document between two others
    def run(f):
      out, vjp = jax.vjp(lambda x, w: f(x, w, seg, kw, dtype=jnp.float32), x, wt)
      return (out,) + vjp(ct)
    ref = jax.jit(lambda: run(gdn_boundary.segmented_causal_depthwise_conv1d))()
    got = jax.jit(lambda: run(gdn_boundary.segmented_causal_depthwise_conv1d_shift))()
    for n, a, r in zip(("out", "dx", "dw"), got, ref):
      self.assertLess(_rel_l2(a, r), 1e-6, msg=n)


if __name__ == "__main__":
  absltest.main()
