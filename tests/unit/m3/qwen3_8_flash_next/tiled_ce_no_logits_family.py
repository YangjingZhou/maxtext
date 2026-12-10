# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A stand-in m3 family whose forward never hands the bridge `[batch, seq, vocab]` logits.

`pre_train_bridge._m3_loss_module` resolves a family from the registered constructor's module, so
registering `create_model` makes this module the family whose loss path yields no z-loss.
"""

import jax.numpy as jnp

from maxtext.m3.models.qwen3_8_flash_next import modeling_qwen3_8_flash_next  # pylint: disable=no-name-in-module


def create_model(*args, **kwargs):
  """The registry entry; the loss module is resolved from this function's module."""
  del args, kwargs


def compute_total_loss(model, input_tokens, target_tokens, *, target_mask=None, **kwargs):
  """Consumes whatever the forward returns (hidden states for the test model) in place of logits."""
  del target_tokens, target_mask, kwargs
  hidden = model(input_tokens)
  return jnp.mean(hidden), {"primary_loss": jnp.mean(hidden), "router_loss": jnp.array(0.0)}


# The bridge's capability probe requires the family to export these; the dense path never calls them.
cross_entropy_loss = modeling_qwen3_8_flash_next.cross_entropy_loss
router_load_balancing_loss = modeling_qwen3_8_flash_next.router_load_balancing_loss
