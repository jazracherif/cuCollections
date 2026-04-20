/*
 * Copyright (c) 2025, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

namespace cuco::detail {

// =============================================================================
// [cuDF groupby/SUM call-graph] SLOT INITIALIZATION FUNCTOR
// =============================================================================
// This functor is the GPU-side work unit for clearing a cuco::static_set.
//
// CALL CHAIN (cuDF hash groupby → cuco → CUB):
//
//   cudf::groupby_hash::compute_groupby()           [compute_groupby.cu]
//     └─ cuco::static_set<...> set{num_keys*2, ...} [constructor]
//          └─ open_addressing_impl::clear_async(stream)    [open_addressing_impl.cuh]
//               └─ storage_.initialize_async(empty_sentinel, stream)
//                    └─ cub::DeviceFor::Bulk(storage_data, capacity, initialize_functor)
//                         └─ cub::detail::for_each::static_kernel<initialize_functor>
//                              └─ initialize_functor::operator()(idx)  ← THIS STRUCT
//
// NSIGHT SYSTEMS OBSERVATION:
//   Kernel: cub::detail::for_each::static_kernel<..., cuco::detail::initialize_functor<long,int>>
//   Duration: ~4.048 ms  (most expensive single step in the groupby kernel sequence)
//   Purpose:  Writes CUDF_SIZE_TYPE_SENTINEL (=2^31-1) into every slot of the hash table.
//             The hash table is allocated at 2× num_input_rows to keep load factor ≤50%.
//             All slots must be pre-filled so that probing threads can distinguish
//             empty slots (sentinel value) from occupied ones.
//
// NOTE: `SizeType` is `cuco::detail::index_type` (int64_t in current builds).
//       `T` is the slot type — for cuDF this is an int32 row-index.
// =============================================================================

/**
 * @brief Functor for initializing device memory with a given value
 *
 * @tparam SizeType Type used for indexing
 * @tparam T Type of value being initialized
 */
template <typename SizeType, typename T>
struct initialize_functor {
  T* const _d_ptr;  ///< Pointer to device memory
  T const _key;     ///< Value to initialize memory with

  /**
   * @brief Constructs functor for initializing device memory
   *
   * @param d_ptr Pointer to device memory to initialize
   * @param key Value to initialize memory with
   */
  __host__ __device__ initialize_functor(T* d_ptr, T key) noexcept : _d_ptr{d_ptr}, _key{key} {}

  /**
   * @brief Device function to initialize memory at given index
   *
   * Writes `_key` (the empty-slot sentinel) into slot `idx`.
   * Called by CUB DeviceFor — one thread per slot, no synchronization needed.
   *
   * @param idx Index into device memory
   */
  __device__ __forceinline__ void operator()(SizeType idx) const noexcept { _d_ptr[idx] = _key; }
};
}  // namespace cuco::detail
