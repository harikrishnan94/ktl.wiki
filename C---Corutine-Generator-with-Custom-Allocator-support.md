`/* Copyright (c) 2025, Oracle and/or its affiliates. */

#pragma once

#include <bit>
#include <cassert>
#include <concepts>
#include <coroutine>
#include <cstddef>
#include <exception>
#include <iterator>
#include <memory>
#include <memory_resource>
#include <new>
#include <optional>
#include <type_traits>
#include <utility>

namespace ktl {
/**
 * @brief A wrapper for storing a memory resource used for coroutine frame
 *        allocation.
 *
 * This structure holds a pointer to a memory resource that is responsible for
 * allocating and deallocating memory for coroutine frames.
 *
 * @note The memory resource pointer is expected to be non-null and must remain
 *       valid for the lifetime of the coroutine.
 */
struct coro_frame_resource {
  std::pmr::memory_resource *res;

  [[gnu::nonnull]] explicit coro_frame_resource(std::pmr::memory_resource *res)
      : res{res} {}
};

/**
 * @brief A coroutine-based generator for yielding values.
 *
 * This class implements a generator leveraging C++20 coroutines. It suspends
 * and resumes execution efficiently while yielding values of type T. An
 * optional custom allocator may be provided to control memory allocation for
 * the coroutine frame.
 *
 * @tparam T Type of the value yielded by the coroutine.
 */
template <typename T>
class generator {
 public:
  // Forward declarations of the promise type and iterator types.
  class promise_type;
  class iterator;

  // Alias for the coroutine handle, which manages the lifetime of the
  // coroutine.
  using handle_type = std::coroutine_handle<promise_type>;

  /**
   * @brief The promise_type for the generator coroutine.
   *
   * This nested class defines the interface between the coroutine and the
   * generator. It specifies how the coroutine is initialized, suspended,
   * resumed, and how yielded values and exceptions are handled.
   */
  class promise_type {
   public:
    // Type aliases for clarity and to ease reference to T and its variants.
    using value_type = std::remove_reference_t<T>;
    using reference_type = std::conditional_t<std::is_reference_v<T>, T, T &>;
    using pointer_type = value_type *;

    /**
     * @brief Constructs the generator return object from the promise.
     *
     * This is called by the coroutine framework. It obtains a coroutine handle
     * from the promise and uses it to construct a generator.
     *
     * @return generator A generator object that holds the coroutine handle.
     */
    generator get_return_object() noexcept {
      // The coroutine_handle is created from the promise object.
      using coroutine_handle = std::coroutine_handle<promise_type>;
      return generator{coroutine_handle::from_promise(*this)};
    }

    /**
     * @brief The initial suspend point of the coroutine.
     *
     * This function is invoked immediately after the coroutine is created.
     * Returning std::suspend_always ensures that the coroutine is suspended
     * before entering the body, giving the caller control over when to start.
     *
     * @return std::suspend_always An awaitable that always suspends.
     */
    [[nodiscard]] constexpr std::suspend_always initial_suspend()
        const noexcept {
      return {};
    }

    /**
     * @brief The final suspend point of the coroutine.
     *
     * This function is called when the coroutine finishes execution. By
     * returning std::suspend_always, it ensures that the coroutine remains
     * suspended after finishing, so the caller can safely destroy the coroutine
     * handle.
     *
     * @return std::suspend_always An awaitable that always suspends at the end.
     */
    [[nodiscard]] constexpr std::suspend_always final_suspend() const noexcept {
      return {};
    }

    /**
     * @brief Handles an lvalue yielded by the coroutine via co_yield.
     *
     * This overload is used when the coroutine yields an lvalue. It stores the
     * address of the yielded value so that it remains accessible between
     * suspensions.
     *
     * @note The value provided to co_yield is allocated in the coroutine frame.
     * Its lifetime extends until the coroutine is destroyed, ensuring safe
     * access.
     *
     * @param value The lvalue being yielded.
     * @return std::suspend_always Awaitable that always suspends after
     * yielding.
     */
    constexpr std::suspend_always yield_value(
        std::remove_reference_t<T> &value) noexcept
      requires(!std::is_rvalue_reference_v<T>)
    {
      // Storing the address is safe because the coroutine frame's lifetime
      // covers all suspensions.
      m_value = std::addressof(value);
      return {};
    }

    /**
     * @brief Handles an rvalue yielded by the coroutine via co_yield.
     *
     * This overload is selected when the coroutine yields an rvalue. Although
     * the value is an rvalue, its address is stored so that the value remains
     * accessible across suspension points.
     *
     * @note As with the lvalue overload, the yielded value resides in the
     * coroutine frame and remains valid until the coroutine is destroyed.
     *
     * @param value The rvalue being yielded.
     * @return std::suspend_always Awaitable that always suspends after
     *                             yielding.
     */
    constexpr std::suspend_always yield_value(
        std::remove_reference_t<T> &&value) noexcept {  // NOLINT
      m_value = std::addressof(value);
      return {};
    }

    /**
     * @brief Captures any exception thrown within the coroutine.
     *
     * If an exception is thrown and not caught within the coroutine, this
     * function captures the exception so that it can be rethrown when the
     * caller resumes the generator.
     */
    void unhandled_exception() { m_exception = std::current_exception(); }

    /**
     * @brief Marks normal completion of the coroutine.
     *
     * This function is called when the coroutine completes without a return
     * value (i.e., via co_return with no argument or by falling off the end).
     * It sets the stored value pointer to nullptr to signal that no further
     * values will be yielded, and returns std::suspend_never to avoid an extra
     * suspend.
     *
     * @return std::suspend_never An awaitable that does not suspend.
     */
    constexpr std::suspend_never return_void() noexcept {
      m_value = nullptr;
      return {};
    }

    /**
     * @brief Retrieves the current yielded value.
     *
     * This function returns a reference to the value stored in the promise.
     * It assumes that the stored pointer is valid (i.e., the coroutine has not
     * completed or yielded a null value).
     *
     * @return reference_type A reference to the current yielded value.
     */
    constexpr reference_type value() const noexcept {
      return static_cast<reference_type>(*m_value);
    }

    /**
     * @brief Rethrows an exception if one was captured during coroutine
     * execution.
     *
     * If the coroutine has thrown an exception and it was captured by
     * unhandled_exception(), this function will rethrow it so the caller can
     * handle it appropriately.
     */
    void rethrow_if_exception() const {
      if (m_exception) {
        std::rethrow_exception(m_exception);
      }
    }

    // Prevent the use of co_await inside the generator coroutine.
    template <typename U>
    auto await_transform(U &&value) -> std::suspend_never = delete;

    /**
     * NOLINTBEGIN(cert-dcl50-cpp): Disable clang tidy warning on C-style
     * variadic function
     * @note Justification for Using C-Style Variadic Functions in new/delete
     *       operators
     * ## Issue:
     * GCC's `-Wmismatched-new-delete` warning is known to produce false
     * positives in scenarios where allocation and deallocation functions are
     * correctly paired but the compiler does not recognize them as such. This
     * issue is particularly prevalent in coroutine memory management due to the
     * way coroutine frames are allocated and later destroyed.
     *
     * ## Causes of False Positives:
     *
     * 1. Inlining Differences:
     *    - If `operator new` is not inlined but `operator delete` is, GCC may
     *      erroneously trigger the warning.
     *    - Reference: GCC Bugzilla [100485]
     *      (https://gcc.gnu.org/bugzilla/show_bug.cgi?id=100485).
     *
     * 2. Custom Allocation/Deallocation Functions:
     *    - When using custom `operator new` and `operator delete` with
     *      `__attribute__((malloc))`, GCC does not properly track the
     *      allocation.
     *    - Reference: GCC Bugzilla [100485]
     *     (https://gcc.gnu.org/bugzilla/show_bug.cgi?id=100485).
     *
     * 3. Coroutine Allocations:
     *    - Coroutines use custom memory allocation for their frame storage, and
     *      GCC may not recognize the matching deallocation in complex coroutine
     *      implementations.
     *    - Reference: Boost Cobalt [Issue #7]
     *      (https://github.com/boostorg/cobalt/issues/7).
     *
     * 4. Complex Scenarios:
     *    - Starting from GCC 11, the compiler aggressively checks all calls to
     *      known deallocation functions, increasing the likelihood of false
     *      positives in scenarios involving custom memory management.
     *    - Reference: Red Hat Blog on GCC 11 Memory Checks
     *      [Part 2]
     *(https://developers.redhat.com/blog/2021/05/05/detecting-memory-management-bugs-with-gcc-11-part-2-deallocation-functions).
     *
     * ## Workaround:
     * To mitigate these false positives, this code uses C-style variadic
     * functions in `operator new` and `operator delete`. This approach
     * ensures:
     * - Proper signature matching without introducing extra template
     *   complexity.
     * - Correct forwarding of extra arguments while bypassing compiler
     *   limitations.
     * - Consistent behavior across different GCC inlining heuristics.
     *
     * While this is not a strictly modern C++ approach, it is necessary to
     * avoid GCC's false positives and ensure proper coroutine memory
     * management.
     */

    /**
     * @brief Custom operator new to allocate the coroutine frame using a
     *        memory_resource.
     *
     * When a coro_frame_resource is passed to the coroutine function,
     * this overload is selected. It uses the provided allocator to allocate the
     * memory for the coroutine frame.
     *
     * @param size The size of the memory block to allocate.
     * @param resource The polymorphic memory resource
     *                 (coro_frame_resource) used for allocating
     *                 the coroutine frame.
     * @return void* Pointer to the allocated memory.
     */
    static void *operator new(std::size_t size, coro_frame_resource resource,
                              ...) {
      return allocate(resource.res, size);
    }

    /**
     * @brief Matching placement delete in case the constructor throws.
     *
     * This ensures that if construction fails, the allocated memory is properly
     * deallocated using the same custom allocator.
     *
     * @param ptr Pointer to the allocated memory.
     * @param size The size of the allocation.
     * @param resource The polymorphic memory resource
     *                 (coro_frame_resource) used for de-allocating
     *                 the coroutine frame.
     */
    static void operator delete(void *ptr, std::size_t size,
                                coro_frame_resource resource, ...) noexcept {
      deallocate(resource.res, ptr, size);
    }

    /**
     * @brief Fallback operator new if no memory_resource is provided.
     *
     * If the coroutine function does not supply an coro_frame_resource,
     * the global operator new is used to allocate the coroutine frame.
     *
     * @param size The size of the memory block to allocate.
     * @return void* Pointer to the allocated memory.
     */
    static void *operator new(std::size_t size) {
      return allocate(std::pmr::new_delete_resource(), size);
    }

    /**
     * @brief Fallback operator delete if no allocator is provided.
     *
     * Frees memory allocated by the fallback operator new.
     *
     * @param ptr Pointer to the memory to free.
     * @param size The size of the memory block.
     */
    static void operator delete(void *ptr, std::size_t size) noexcept {
      deallocate(ptr, size);
    }

    /**
     * @brief Delete the overloads accepting explicit alignment parameters.
     *
     * Justification:
     *
     * 1. The C++20 standard (see, for example,
     *    https://en.cppreference.com/w/cpp/language/coroutines) specifies that
     * when a coroutine is transformed, the compiler first looks for allocation
     * functions in the promise type’s scope and performs overload resolution
     * using a single argument of type std::size_t. If no viable overload is
     * found, it falls back to the global operator new(std::size_t).
     *
     * 2. Overloads that accept explicit alignment parameters (e.g., taking a
     * std::align_val_t) are not selected by current compilers when allocating
     * coroutine frames. This is documented in GCC Bug 104177:
     *    https://gcc.gnu.org/bugzilla/show_bug.cgi?id=104177
     *
     * 3. Further, discussions and patch notes (e.g., the GCC patch “[C++
     * coroutines] Initial implementation pushed to master” at
     * https://gcc.gnu.org/ml/gcc-patches/2020-01/msg01096.html and Clang issue
     * #54881 at https://github.com/llvm/llvm-project/issues/54881) confirm that
     * using such overloads introduces ambiguity and unintended behavior.
     *
     * Deleting these overloads prevents unnecessary complexity and ensures that
     * only the intended allocation functions, which accept just a std::size_t
     * argument, are used for coroutine frame allocation.
     */

    /**
     * @brief Deleted overload of operator new with explicit alignment.
     *
     * This overload is not used by current compilers for coroutine allocation.
     * The global `operator new` is used instead when no allocator is provided.
     *
     * @param size The requested size of the memory block.
     * @param align The required memory alignment.
     * @return void* (deleted)
     */
    static void *operator new(std::size_t size,
                              std::align_val_t align) = delete;

    /**
     * @brief Deleted overload of operator new that supports explicit alignment.
     *
     * When an allocator is passed to the coroutine function, this overload
     * would normally allocate memory with a specified alignment. However,
     * no compilers currently select this overload, so it is deleted.
     *
     * @param size The requested size of the memory block.
     * @param align The required memory alignment.
     * @param memory_resource_arg Tag to indicate a custom allocator.
     * @param res The memory resource used for allocation.
     * @return void* (deleted)
     */
    static void *operator new(std::size_t size, std::align_val_t align,
                              coro_frame_resource resource, ...) = delete;

    /* NOLINTEND(cert-dcl50-cpp): Disable clang tidy warning on C-style variadic
     * function */

   private:
    /**
     * @brief Allocates memory for the coroutine frame using the provided memory
     *        resource.
     *
     * This function ensures that the allocated memory is properly aligned and
     * reserves additional space for storing the memory resource pointer.
     *
     * @param res Pointer to the memory resource used for allocation.
     * @param size The requested size of the memory block.
     * @param align The minimum alignment requirement (default is
     *              alignof(std::max_align_t)).
     * @return void* Pointer to the allocated memory block.
     */
    [[using gnu: nonnull, malloc, alloc_size(2), alloc_align(3)]] static void *
    allocate(std::pmr::memory_resource *res, std::size_t size,
             std::size_t align = alignof(std::max_align_t)) {
      const auto alloc_size = compute_alloc_size(size, align);
      auto *ptr = res->allocate(alloc_size, align);
      *std::bit_cast<frame_footer *>(static_cast<std::byte *>(ptr) + size) =
          res;
      return ptr;
    }

    /**
     * @brief Deallocates memory for the coroutine frame using the provided
     *        memory resource.
     *
     * This function retrieves the originally allocated size and alignment, then
     * uses the memory resource to release the allocated memory.
     *
     * @param res Pointer to the memory resource used for deallocation.
     * @param ptr Pointer to the memory block to free.
     * @param size The originally requested size of the memory block.
     * @param align The minimum alignment requirement (default is
     *              alignof(std::max_align_t)).
     */
    [[gnu::nonnull]] static void deallocate(
        std::pmr::memory_resource *res, void *ptr, std::size_t size,
        std::size_t align = alignof(std::max_align_t)) noexcept {
      const auto alloc_size = compute_alloc_size(size, align);
      res->deallocate(ptr, alloc_size, align);
    }

    /**
     * @brief Deallocates memory for the coroutine frame using the memory
     *        resource stored in the block.
     *
     * This function retrieves the memory resource pointer from the allocated
     * memory block, then deallocates the memory using the same resource.
     *
     * @param ptr Pointer to the memory block to free.
     * @param size The originally requested size of the memory block.
     * @param align The minimum alignment requirement (default is
     *              alignof(std::max_align_t)).
     */
    [[gnu::nonnull]] static void deallocate(
        void *ptr, std::size_t size,
        std::size_t align = alignof(std::max_align_t)) noexcept {
      const auto alloc_size = compute_alloc_size(size, align);
      auto *res =
          *std::bit_cast<frame_footer *>(static_cast<std::byte *>(ptr) + size);
      res->deallocate(ptr, alloc_size, align);
    }

    /**
     * @brief Computes the adjusted allocation size with proper alignment.
     *
     * This function ensures that the requested memory size is properly aligned
     * and reserves additional space for storing the memory resource pointer.
     *
     * @param size Reference to the requested size, which will be updated to
     *             meet alignment constraints.
     * @param align Reference to the requested alignment, which will be updated
     *              to be at least as large as the alignment required for
     *              storing the memory resource pointer.
     * @return std::size_t The total adjusted size including alignment and
     *                     footer overhead.
     */
    static std::size_t compute_alloc_size(std::size_t &size,
                                          std::size_t &align) noexcept {
      size = align_up(size, alignof(frame_footer));
      align = std::max(align, alignof(frame_footer));
      return size + sizeof(frame_footer);
    }

    /**
     * @brief Type alias for storing the pointer to the memory resource used for
     *        allocation.
     */
    using frame_footer = std::pmr::memory_resource *;

    // m_value stores a pointer to the currently yielded value.
    // It is safe to store this pointer because the coroutine frame, which holds
    // the value, remains valid until the coroutine is destroyed.
    pointer_type m_value;
    // m_exception captures any exception thrown during the execution of the
    // coroutine.
    std::exception_ptr m_exception;
  };

  // Default constructor.
  generator() = default;

  // Copying is disabled because coroutine handles cannot be safely copied.
  generator(const generator &) = delete;
  generator &operator=(const generator &) = delete;

  /**
   * @brief Move constructor.
   *
   * Transfers ownership of the coroutine handle from another generator.
   * After the move, the source generator is left in a valid but unspecified
   * state.
   *
   * @param other The generator to move from.
   */
  generator(generator &&other) noexcept
      : m_coro{std::exchange(other.m_coro, {})} {}

  /**
   * @brief Move assignment operator.
   *
   * Swaps the coroutine handles between two generators. This transfers
   * ownership of the underlying coroutine frame.
   *
   * @param rhs The generator to move resources from.
   * @return Reference to this generator.
   */
  generator &operator=(generator &&rhs) noexcept {
    using std::swap;
    swap(m_coro, rhs.m_coro);
    return *this;
  }

  /**
   * @brief Destructor.
   *
   * Ensures that the coroutine is properly destroyed when the generator goes
   * out of scope. If the coroutine is still active, its associated resources
   * are freed.
   */
  ~generator() {
    if (m_coro) {
      m_coro.destroy();
    }
  }

  /**
   * @brief Returns an iterator to traverse the generated values.
   *
   * This method resumes the coroutine (if necessary) and returns an iterator
   * that can be used in range-based for loops and standard algorithms.
   *
   * @return iterator An iterator positioned at the first yielded value.
   */
  iterator begin() noexcept { return iterator{*this}; }

  /**
   * @brief Returns a sentinel representing the end of the generator.
   *
   * The sentinel is used to compare with the iterator to determine when the
   * coroutine has finished execution.
   *
   * @return std::default_sentinel_t Sentinel indicating completion.
   */
  std::default_sentinel_t end() noexcept { return {}; }

  /**
   * @brief Resumes coroutine execution to obtain the next yielded value.
   *
   * If the coroutine is still active, this function resumes its execution,
   * retrieves the next yielded value, and returns it wrapped in a
   * std::optional. If the coroutine has finished, it returns std::nullopt. If
   * an exception was thrown during execution, it is rethrown to the caller.
   *
   * @return std::optional<T> Optional containing the next value, or nullopt if
   *         finished.
   * @throws std::exception if an exception occurred in the coroutine.
   */
  std::optional<T> next()
    requires(std::copyable<T>)
  {
    if (!done()) {
      advance();
      if (!done()) {
        return std::move(value());
      }
    }
    return std::nullopt;
  }

 private:
  /**
   * @brief Checks whether the coroutine has finished execution.
   *
   * @return true if the coroutine is done, false otherwise.
   */
  [[nodiscard]] bool done() const noexcept { return m_coro.done(); }

  /**
   * @brief Resumes the coroutine and checks for exceptions.
   *
   * This method resumes the coroutine. After resumption, it checks if an
   * exception was thrown and rethrows it.
   */
  void advance() {
    m_coro.resume();
    m_coro.promise().rethrow_if_exception();
  }

  /**
   * @brief Retrieves the current yielded value from the coroutine.
   *
   * This function returns a reference to the value stored in the promise.
   * It asserts that the coroutine is not finished.
   *
   * @return promise_type::reference_type Reference to the current yielded
   *                                      value.
   */
  promise_type::reference_type &value() const noexcept {
    assert(!done());
    return m_coro.promise().value();
  }

  /**
   * @brief Private constructor used by the promise to construct a generator.
   *
   * @param h The coroutine handle obtained from the promise.
   */
  explicit generator(handle_type h) : m_coro{h} {}

  // m_coro holds the coroutine handle that manages the generator's execution.
  handle_type m_coro = nullptr;

 public:
  /**
   * @brief Input iterator for traversing the generator's yielded values.
   *
   * This iterator conforms to the C++ Input Iterator requirements and allows
   * iteration over the sequence of values produced by the coroutine.
   */
  class iterator {
   public:
    using value_type = generator::promise_type::value_type;
    using reference_type = generator::promise_type::reference_type;
    using difference_type = std::ptrdiff_t;

    /**
     * @brief Constructs an iterator from a generator reference.
     *
     * The iterator holds a pointer to the generator and immediately resumes
     * the coroutine to produce the first yielded value.
     *
     * @param gen Reference to the generator.
     */
    explicit iterator(generator &gen) noexcept : m_gen{&gen} {
      m_gen->advance();
    }

    // Default constructor for creating an end iterator.
    iterator() = default;

    /**
     * @brief Dereferences the iterator to access the current value.
     *
     * @return T& Reference to the current yielded value.
     */
    reference_type operator*() const noexcept { return m_gen->value(); }

    /**
     * @brief Provides pointer-like access to the current yielded value's
     * members.
     *
     * @return T* Pointer to the current yielded value.
     */
    auto operator->() const noexcept { return &m_gen->value(); }

    /**
     * @brief Advances the iterator to the next yielded value.
     *
     * This increments the iterator by resuming the coroutine to obtain the next
     * value.
     *
     * @return iterator& Reference to this iterator.
     */
    iterator &operator++() {
      m_gen->advance();
      return *this;
    }

    /**
     * @brief Compares the iterator with a sentinel to check for completion.
     *
     * The iterator is considered equal to the sentinel if the underlying
     * coroutine has finished execution.
     *
     * @param other A default sentinel.
     * @return true if the generator is done, false otherwise.
     */
    bool operator==(
        const std::default_sentinel_t & /* other */) const noexcept {
      return m_gen->done();
    }

    /**
     * @brief Compares two iterators for equality.
     *
     * Two iterators are equal if they refer to the same generator instance.
     *
     * @param other The iterator to compare with.
     * @return true if both iterators point to the same generator, false
     *              otherwise.
     */
    bool operator==(const iterator &other) const noexcept {
      return m_gen == other.m_gen;
    }

   private:
    // m_gen points to the generator instance being iterated.
    generator *m_gen;
  };
};
}  // namespace ktl
`