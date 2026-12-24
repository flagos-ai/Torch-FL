# Copyright 2026 FlagOS Contributors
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

function(flagos_configure_nvidia_native_host_architectures target)
  # ATen List_inl.h uses implicit typename in a dependent type in CUDA sources.
  set_property(TARGET ${target} PROPERTY CUDA_STANDARD 20)
  set(architectures "$ENV{FLAGOS_NVIDIA_CUDA_ARCHITECTURES}")
  if(DEFINED FLAGOS_NVIDIA_CUDA_ARCHITECTURES)
    set(architectures "${FLAGOS_NVIDIA_CUDA_ARCHITECTURES}")
  endif()

  if(architectures STREQUAL "")
    # Carry device binaries for Ampere and Hopper. A CUDA minor
    # compatibility driver can load these without compiling newer-toolkit PTX.
    set_property(TARGET ${target} APPEND PROPERTY CUDA_ARCHITECTURES 80-real 90-real)
  else()
    set_property(TARGET ${target} PROPERTY CUDA_ARCHITECTURES "${architectures}")
  endif()
endfunction()
