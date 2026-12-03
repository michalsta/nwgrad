# ── The old-walker comparison (NWGRAD_OLDWALK_CMP, off by default) ────────────────
#
# 858a6fd replaced six affine traceback walkers (guide, gradient and path, each over
# score tables and over pointers) with one walk, walk_affine.  This builds the library as
# it stood just before (OLDWALK_REV, the parent of 858a6fd) beside the current one, in one
# binary, and holds the two against each other on random problems: scores, aligned
# strings, index paths, guides and both gradient consumers must agree exactly, at every
# ISA level.  See tests/oldwalk/oldwalk_cmp.cpp.
#
# The old sources are not vendored: they are read from git at configure time, so the
# checkout needs history back to OLDWALK_REV (in CI: fetch-depth 0).  Each file gets two
# mechanical edits so the old library can live in namespace oldnw next to the current
# one: `#pragma once` becomes an include guard of its own (GCC's pragma-once matching
# could otherwise coalesce an old header with a current one), and every NWGRAD_ macro is
# renamed OLDNW_ (both versions define some of the same macros, and the old environment
# knobs, e.g. NWGRAD_ISA, must not steer the old copy).
#
# Needs from the test block: nwgrad_test_level_objects() and the per-ISA lists of the
# current level objects (NWGRAD_TEST_LEVEL_OBJS_<isa>, NWGRAD_TEST_LEVEL_OBJS_common).

set(OLDWALK_REV 5d97c38dff749214f647eb8097b944a191b178b3)
set(_ow_src_dir src/nwgrad/cpp/nwgrad)
set(_ow_files
    aligner.hpp aligner_simd.hpp align_params.hpp alphabet.hpp subst_matrix.hpp
    dp_buffer.hpp simd_levels.hpp simd_levels.cpp level_common.inc
    kernels_impl.inl kernels_pointers_impl.inl hb_kernel_impl.inl row_kernel_impl.inl
    inter_kernel_impl.inl inter_soft_impl.inl soft_kernel_impl.inl)
if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    set(_ow_isas baseline avx2 avx512)
    set(_ow_flags_baseline "")
    set(_ow_flags_avx2 "-mavx2;-mfma")
    set(_ow_flags_avx512 "-mavx512f;-mavx512dq;-mavx512vl;-mavx512bw")
elseif (CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
    set(_ow_isas neon)
    set(_ow_flags_neon "")
else()
    set(_ow_isas "")
endif()
foreach(isa ${_ow_isas})
    list(APPEND _ow_files level_${isa}.cpp)
endforeach()

# Without git (a build container, an archive): NWGRAD_OLDWALK_SRC names a directory that
# holds those files as `git archive ${OLDWALK_REV} src/nwgrad/cpp/nwgrad` extracts them.
set(NWGRAD_OLDWALK_SRC "" CACHE PATH "Old library sources (default: read from git)")
if (NOT NWGRAD_OLDWALK_SRC)
    find_package(Git REQUIRED)
    execute_process(COMMAND ${GIT_EXECUTABLE} -C ${CMAKE_SOURCE_DIR} cat-file -e ${OLDWALK_REV}^{commit}
                    RESULT_VARIABLE _ow_rc OUTPUT_QUIET ERROR_QUIET)
    if (NOT _ow_rc EQUAL 0)
        message(FATAL_ERROR "NWGRAD_OLDWALK_CMP needs the git history back to ${OLDWALK_REV} "
                            "(a full clone, or git fetch --unshallow), or NWGRAD_OLDWALK_SRC")
    endif()
endif()

set(_ow_out ${CMAKE_BINARY_DIR}/oldwalk/nwgrad_old)
file(MAKE_DIRECTORY ${_ow_out})
foreach(f ${_ow_files})
    if (NWGRAD_OLDWALK_SRC)
        file(READ ${NWGRAD_OLDWALK_SRC}/${_ow_src_dir}/${f} _ow_text)
    else()
        execute_process(COMMAND ${GIT_EXECUTABLE} -C ${CMAKE_SOURCE_DIR} show ${OLDWALK_REV}:${_ow_src_dir}/${f}
                        OUTPUT_VARIABLE _ow_text RESULT_VARIABLE _ow_rc)
        if (NOT _ow_rc EQUAL 0)
            message(FATAL_ERROR "oldwalk: cannot read ${f} at ${OLDWALK_REV}")
        endif()
    endif()
    string(MAKE_C_IDENTIFIER "${f}" _ow_id)
    string(FIND "${_ow_text}" "#pragma once" _ow_po)
    if (_ow_po GREATER -1)
        string(REPLACE "#pragma once" "#ifndef OLDNW_GUARD_${_ow_id}\n#define OLDNW_GUARD_${_ow_id}" _ow_text "${_ow_text}")
        string(APPEND _ow_text "\n#endif  // OLDNW_GUARD_${_ow_id}\n")
    endif()
    string(REPLACE "NWGRAD_" "OLDNW_" _ow_text "${_ow_text}")
    set(_ow_text "// ${OLDWALK_REV}:${_ow_src_dir}/${f}, NWGRAD_ renamed OLDNW_ (tests/oldwalk/oldwalk.cmake)\n${_ow_text}")
    set(_ow_prev "")
    if (EXISTS ${_ow_out}/${f})
        file(READ ${_ow_out}/${f} _ow_prev)
    endif()
    if (NOT _ow_prev STREQUAL _ow_text)   # rewritten only when changed: no rebuild per configure
        file(WRITE ${_ow_out}/${f} "${_ow_text}")
    endif()
endforeach()

# One wrapper unit per old .cpp: the standard headers at global scope, then the old unit
# inside namespace oldnw.
set(_ow_units "")
foreach(u simd_levels ${_ow_isas})
    if (u STREQUAL "simd_levels")
        set(_ow_cpp simd_levels.cpp)
    else()
        set(_ow_cpp level_${u}.cpp)
    endif()
    file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/oldwalk/old_${u}.cpp CONTENT
"#include \"oldnw_prelude.hpp\"
namespace oldnw {
#include \"nwgrad_old/${_ow_cpp}\"
}
" @ONLY)
endforeach()

function(_ow_objects name)
    nwgrad_test_level_objects(${name} "" ${ARGN})
    target_include_directories(${name} PRIVATE ${CMAKE_SOURCE_DIR}/tests/oldwalk ${CMAKE_BINARY_DIR}/oldwalk)
endfunction()

# Link order as for nwgrad_tests (see there): every baseline-compiled object first, then
# each wider ISA's, old and current together, so no COMDAT copy compiled for a wider ISA
# is kept for a narrower caller.
add_library(nwgrad_oldwalk_main OBJECT tests/oldwalk/oldwalk_cmp.cpp)
target_include_directories(nwgrad_oldwalk_main PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/oldwalk ${CMAKE_BINARY_DIR}/oldwalk src/nwgrad/cpp/nwgrad)
target_compile_features(nwgrad_oldwalk_main PRIVATE cxx_std_20)
target_compile_options(nwgrad_oldwalk_main PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>)
target_compile_definitions(nwgrad_oldwalk_main PRIVATE _GLIBCXX_ASSERTIONS OLDWALK_REV_HEX=${OLDWALK_REV}
    $<$<CXX_COMPILER_ID:Clang,AppleClang>:_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_DEBUG>)
_ow_objects(nwgrad_oldwalk_old_simd_levels ${CMAKE_BINARY_DIR}/oldwalk/old_simd_levels.cpp)
set(_ow_link $<TARGET_OBJECTS:nwgrad_oldwalk_main> $<TARGET_OBJECTS:nwgrad_oldwalk_old_simd_levels>
             ${NWGRAD_TEST_LEVEL_OBJS_common})
# The current levels in their order (baseline, sse4, avx2, avx512 / neon), the old
# level of the same name beside each.
foreach(isa ${NWGRAD_TEST_LEVEL_ISAS})
    list(APPEND _ow_link ${NWGRAD_TEST_LEVEL_OBJS_${isa}})
    if (isa IN_LIST _ow_isas)
        _ow_objects(nwgrad_oldwalk_old_${isa} ${CMAKE_BINARY_DIR}/oldwalk/old_${isa}.cpp)
        if (_ow_flags_${isa})
            target_compile_options(nwgrad_oldwalk_old_${isa} PRIVATE ${_ow_flags_${isa}})
        endif()
        list(APPEND _ow_link $<TARGET_OBJECTS:nwgrad_oldwalk_old_${isa}>)
    endif()
endforeach()
add_executable(nwgrad_oldwalk_cmp ${_ow_link})
target_link_libraries(nwgrad_oldwalk_cmp PRIVATE Threads::Threads)
if (NWGRAD_SANITIZE)
    target_compile_options(nwgrad_oldwalk_main PRIVATE ${NWGRAD_SANITIZE_FLAGS} ${NWGRAD_SANITIZE_TEST_FLAGS})
    target_compile_definitions(nwgrad_oldwalk_main PRIVATE ${NWGRAD_SANITIZE_DEFS})
    target_link_options(nwgrad_oldwalk_cmp PRIVATE ${NWGRAD_SANITIZE_FLAGS})
endif()

# One ctest entry per backend; a level the CPU lacks is skipped (exit 77).  The count is
# small by default (NWGRAD_OLDWALK_ITERS, 8 cases per iteration); a release run passes
# --iters itself (docs/release-validation.md).
foreach(isa scalar_fallback sse2 sse4 avx2 avx512 neon)
    add_test(NAME oldwalk_${isa} COMMAND nwgrad_oldwalk_cmp --isa ${isa})
    set_tests_properties(oldwalk_${isa} PROPERTIES SKIP_RETURN_CODE 77)
endforeach()
