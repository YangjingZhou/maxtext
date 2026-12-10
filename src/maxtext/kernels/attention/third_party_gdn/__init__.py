# Copyright 2026 Google LLC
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
"""Vendored Tokamax Gated Delta Net / KDA Pallas kernels (tokamax 0.0.19.dev20261210, Apache-2.0, see LICENSE).

Only the modules reachable from `tokamax._src.ops.kda` are copied, with `tokamax._src` imports rewritten to this
package so they coexist with the installed tokamax. Local changes:
  * absl flags are renamed `tokamax_*` -> `vgdn_tokamax_*` (no clash with the installed tokamax's flags);
  * `kda.utils.get_interpret` keeps Mosaic lowering on a CPU host when `vgdn_tokamax_cross_compile` is set (AOT).
"""
