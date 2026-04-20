/*
 * Copyright (c) 2023-2025, NVIDIA CORPORATION.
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
 */

#pragma once

#include <cuco/detail/bitwise_compare.cuh>
#include <cuco/detail/pair/traits.hpp>

#include <cuda/std/tuple>

// =============================================================================
// [cuDF groupby/SUM call-graph] SLOT ACCESS & FILTER FUNCTORS
// =============================================================================
// These two functors are the predicates/transformers used inside
// `retrieve_all()` to enumerate only the populated slots in the hash table.
//
// CALL CHAIN (extract_populated_keys → retrieve_all → DeviceSelect):
//
//   cudf::groupby_hash::extract_populated_keys()          [compute_groupby.cu]
//     └─ cuco::static_set::retrieve_all(output_begin, stream)  [static_set.inl]
//          └─ open_addressing_impl::retrieve_all(output_begin, stream) [open_addressing_impl.cuh]
//               └─ cub::DeviceSelect::If(
//                      begin  = thrust::transform_iterator(counting_iter, get_slot{...}),
//                      is_filled = slot_is_filled{empty_sentinel, erased_sentinel}
//                  )
//                    NSIGHT: DeviceCompactInitKernel   (device-wide prefix-sum scratch init)
//                    NSIGHT: DeviceSelectSweepKernel   (stream-compaction: keeps filled slots)
//
// NSIGHT SYSTEMS OBSERVATION (retrieve_all → cub::DeviceSelect::If):
//   Kernel 1: cub::detail::scan::DeviceCompactInitKernel<...>
//   Kernel 2: cub::detail::select::DeviceSelectSweepKernel<
//                 thrust::transform_iterator<get_slot<false,storage_ref>, counting_iter>,
//                 slot_is_filled<false, long>>
//   Combined purpose: copy every slot whose key ≠ empty_sentinel and ≠ erased_sentinel
//                     to a contiguous output buffer; write occupied count to d_num_out.
//   After this, a DtoH memcpy reads `h_num_out` to know how many unique keys were found.
// =============================================================================

namespace cuco::detail::open_addressing_ns {

/**
 * @brief Device functor returning the content of the slot indexed by `idx`
 *
 * Used as the `UnaryOp` of a `thrust::transform_iterator` passed to `cub::DeviceSelect::If`
 * inside `retrieve_all()`.  Maps a flat slot index → the key (or key+value pair) stored there.
 *
 * @tparam HasPayload Flag indicating whether the slot contains a payload
 * @tparam StorageRef Storage ref type
 */
template <bool HasPayload, typename StorageRef>
struct get_slot {
  StorageRef storage_;  ///< Storage ref

  /**
   * @brief Constructs `get_slot` functor with the given storage ref.
   *
   * @param s Input storage ref
   */
  explicit constexpr get_slot(StorageRef s) noexcept : storage_{s} {}

  /**
   * @brief Accesses the slot content with the given index.
   *
   * Returns the raw value stored at physical slot `idx`.  For a set (no payload)
   * this is just the key; for a map it returns a cuda::std::tuple{key, value}.
   * Called once per slot by the CUB sweep kernel during `retrieve_all`.
   *
   * @param idx The slot index
   * @return The slot content
   */
  __device__ constexpr auto operator()(typename StorageRef::size_type idx) const noexcept
  {
    if constexpr (HasPayload) {
      auto const [first, second] = *(storage_.data() + idx);
      return cuda::std::tuple{first, second};
    } else {
      return *(storage_.data() + idx);
    }
  }
};

/**
 * @brief Device functor returning whether the given slot is filled
 *
 * This is the `SelectOp` (predicate) supplied to `cub::DeviceSelect::If` inside
 * `retrieve_all()`.  Returns `true` when the slot's key is neither the
 * empty-slot sentinel nor the erased-slot sentinel — i.e., the slot holds a
 * real inserted key.
 *
 * For cuDF hash groupby the empty sentinel is `CUDF_SIZE_TYPE_SENTINEL` (INT32_MAX).
 * There is no erased sentinel so `erased_sentinel_` is set to the same value,
 * meaning the erased check always returns false and only the empty check matters.
 *
 * @tparam HasPayload Flag indicating whether the slot contains a payload
 * @tparam T The slot key type
 */
template <bool HasPayload, typename T>
struct slot_is_filled {
  T empty_sentinel_;   ///< The value of the empty key sentinel
  T erased_sentinel_;  ///< Key value that represents an erased slot

  /**
   * @brief Constructs `slot_is_filled` functor with the given sentinels
   *
   * @param empty_sentinel Key sentinel indicating an empty slot
   * @param erased_sentinel Key sentinel indicating an erased slot
   */
  explicit constexpr slot_is_filled(T empty_sentinel, T erased_sentinel) noexcept
    : empty_sentinel_{empty_sentinel}, erased_sentinel_{erased_sentinel}
  {
  }

  /**
   * @brief Indicates if the target slot `slot` is filled.
   *
   * @tparam S The slot type
   *
   * @param slot The slot
   *
   * @return `true` if slot is filled
   */
  template <typename S>
  __device__ constexpr bool operator()(S slot) const noexcept
  {
    auto const key = [&]() {
      if constexpr (HasPayload) {
        // required by thrust zip iterator in `retrieve_all`
        if constexpr (cuco::detail::is_cuda_std_pair_like<S>::value) {
          return cuda::std::get<0>(slot);
        } else {
          return slot.first;
        }
      } else {
        return slot;
      }
    }();
    return not(cuco::detail::bitwise_compare(key, empty_sentinel_) or
               cuco::detail::bitwise_compare(key, erased_sentinel_));
  }
};

}  // namespace cuco::detail::open_addressing_ns
