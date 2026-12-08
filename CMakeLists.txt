cmake_minimum_required(VERSION 3.21)
project(stem_comm VERSION 1.0.0 LANGUAGES CXX)

option(STEM_COMM_NO_EXCEPTIONS_RTTI "Compile stem_comm without C++ exceptions and RTTI" OFF)
option(STEM_COMM_WARNINGS_AS_ERRORS "Treat compiler warnings as errors in stem_comm" ${PROJECT_IS_TOP_LEVEL})
option(STEM_COMM_BUILD_TESTS "Build stem_comm unit tests and header purity checks" ${PROJECT_IS_TOP_LEVEL})

if(STEM_COMM_BUILD_TESTS)
    enable_testing()
endif()

if(NOT TARGET keel::keel)
    find_package(keel QUIET CONFIG)
endif()
if(NOT TARGET keel::keel)
    include(FetchContent)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../keel/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL)
        set(FETCHCONTENT_SOURCE_DIR_KEEL "${CMAKE_CURRENT_SOURCE_DIR}/../keel" CACHE PATH "Local keel checkout")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/keel/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL)
        set(FETCHCONTENT_SOURCE_DIR_KEEL "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/keel" CACHE PATH "Local keel checkout")
    endif()
    if(STEM_COMM_NO_EXCEPTIONS_RTTI)
        set(KEEL_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
    endif()
    FetchContent_Declare(
        keel
        GIT_REPOSITORY https://github.com/keelcpp/keel.git
        GIT_TAG        4d7151744f7963edfaf5bb50a701efac344f769e
    )
    FetchContent_MakeAvailable(keel)
endif()

if(NOT TARGET keel::fft)
    find_package(keel_fft QUIET CONFIG)
    if(TARGET keel::keel_fft AND NOT TARGET keel::fft)
        add_library(keel::fft ALIAS keel::keel_fft)
    endif()
endif()
if(NOT TARGET keel::fft)
    include(FetchContent)
    set(KEEL_FFT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../fft/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL_FFT)
        set(FETCHCONTENT_SOURCE_DIR_KEEL_FFT "${CMAKE_CURRENT_SOURCE_DIR}/../fft" CACHE PATH "Local keel_fft checkout")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/fft/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL_FFT)
        set(FETCHCONTENT_SOURCE_DIR_KEEL_FFT "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/fft" CACHE PATH "Local keel_fft checkout")
    endif()
    if(STEM_COMM_NO_EXCEPTIONS_RTTI)
        set(KEEL_FFT_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
    endif()
    FetchContent_Declare(
        keel_fft
        GIT_REPOSITORY https://github.com/keelcpp/fft.git
        GIT_TAG        f4875864b6bf0589da025be3d5bf5ae9f1915f81
    )
    FetchContent_MakeAvailable(keel_fft)
endif()

if(NOT TARGET stem::signal)
    find_package(stem_signal QUIET CONFIG)
    if(TARGET stem::stem_signal AND NOT TARGET stem::signal)
        add_library(stem::signal ALIAS stem::stem_signal)
    endif()
endif()
if(NOT TARGET stem::signal)
    include(FetchContent)
    set(STEM_SIGNAL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../poly/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_STEM_POLY)
        set(FETCHCONTENT_SOURCE_DIR_STEM_POLY "${CMAKE_CURRENT_SOURCE_DIR}/../poly" CACHE PATH "Local stem_poly checkout")
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../interp/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_STEM_INTERP)
        set(FETCHCONTENT_SOURCE_DIR_STEM_INTERP "${CMAKE_CURRENT_SOURCE_DIR}/../interp" CACHE PATH "Local stem_interp checkout")
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../signal/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_STEM_SIGNAL)
        set(FETCHCONTENT_SOURCE_DIR_STEM_SIGNAL "${CMAKE_CURRENT_SOURCE_DIR}/../signal" CACHE PATH "Local stem_signal checkout")
    endif()
    if(STEM_COMM_NO_EXCEPTIONS_RTTI)
        set(STEM_SIGNAL_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
    endif()
    FetchContent_Declare(
        stem_signal
        GIT_REPOSITORY https://github.com/stemcpp/signal.git
        GIT_TAG        52daa20b265d4c6ca63211f9b67f8e1085fc03b2
    )
    FetchContent_MakeAvailable(stem_signal)
endif()

add_library(stem_comm STATIC
    src/modulation.cpp
    src/pulse_compand.cpp
    src/scrambler_errors.cpp
    src/block_coding.cpp
    src/conv_coding.cpp
    src/source_coding.cpp
    src/fsk_ofdm_apsk.cpp
    src/mil188_channel.cpp
    src/system_objects.cpp
)
add_library(stem::comm ALIAS stem_comm)

target_link_libraries(stem_comm
    PUBLIC  keel::keel
    PRIVATE keel::fft stem::signal
)

target_compile_features(stem_comm PUBLIC cxx_std_20)
set_target_properties(stem_comm PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(stem_comm PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

if(MSVC)
    if(STEM_COMM_NO_EXCEPTIONS_RTTI)
        string(REGEX REPLACE "/EH[a-z]+" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        string(REGEX REPLACE "/GR" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        target_compile_options(stem_comm PUBLIC /EHs-c- /GR-)
        target_compile_definitions(stem_comm PUBLIC _HAS_EXCEPTIONS=0)
    endif()
else()
    if(STEM_COMM_NO_EXCEPTIONS_RTTI)
        target_compile_options(stem_comm PUBLIC -fno-exceptions -fno-rtti)
    endif()
endif()

keel_enforce_guidelines(stem_comm
    SCOPE ALL
    BAN_STL ON
    BAN_RAW_INTS ALL
    BAN_RAW_FLOATS ALL
    BAN_ARITHMETIC_STATIC_CAST ALL
    ALLOW_STDEXCEPT OFF
    ALLOWED_ANGLE_PREFIXES "keel/" "stem/"
    HEADERS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include"
    SCAN_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/src"
    STANDALONE_HEADERS ${STEM_COMM_BUILD_TESTS}
    TEST_NAME test_guidelines_headers
    WARNINGS ON
    WARNINGS_AS_ERRORS ${STEM_COMM_WARNINGS_AS_ERRORS}
)

include(CMakePackageConfigHelpers)
install(TARGETS stem_comm EXPORT stem_commTargets
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)
install(DIRECTORY include/stem DESTINATION include)
install(EXPORT stem_commTargets
    FILE stem_commTargets.cmake
    NAMESPACE stem::
    DESTINATION lib/cmake/stem_comm
)
configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/stem_commConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/stem_commConfig.cmake"
    INSTALL_DESTINATION lib/cmake/stem_comm
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/stem_commConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMinorVersion
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/stem_commConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/stem_commConfigVersion.cmake"
    DESTINATION lib/cmake/stem_comm
)

if(STEM_COMM_BUILD_TESTS)
    enable_testing()

    add_executable(test_comm tests/test_comm.cpp)
    target_link_libraries(test_comm PRIVATE stem::comm)
    keel_enforce_guidelines(test_comm
        SCOPE ALL
        BAN_STL ON
        BAN_RAW_INTS ALL
        BAN_RAW_FLOATS ALL
        BAN_ARITHMETIC_STATIC_CAST ALL
        ALLOW_STDEXCEPT OFF
        ALLOWED_ANGLE_PREFIXES "keel/" "stem/"
        WARNINGS ON
        WARNINGS_AS_ERRORS ${STEM_COMM_WARNINGS_AS_ERRORS}
    )
    add_test(NAME test_comm COMMAND test_comm)

    get_target_property(KEEL_CORE_INC_DIRS keel::keel INTERFACE_INCLUDE_DIRECTORIES)
    set(KEEL_CORE_INC_CLEAN "")
    foreach(IDIR IN LISTS KEEL_CORE_INC_DIRS)
        string(REGEX REPLACE "\\$<BUILD_INTERFACE:([^>]+)>" "\\1" IDIR_STRIPPED "${IDIR}")
        if(NOT IDIR_STRIPPED MATCHES "\\$<INSTALL_INTERFACE:" AND EXISTS "${IDIR_STRIPPED}")
            list(APPEND KEEL_CORE_INC_CLEAN "${IDIR_STRIPPED}")
        endif()
    endforeach()
    string(REPLACE ";" "|" KEEL_DEP_INC_JOINED "${KEEL_CORE_INC_CLEAN}")
    string(REPLACE ";" "|" KEEL_STD_INC_JOINED "${CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES}")

    add_test(
        NAME test_header_purity
        COMMAND ${CMAKE_COMMAND}
            "-DKEEL_INCLUDE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/include"
            "-DKEEL_DEP_INC_DIRS=${KEEL_DEP_INC_JOINED}"
            "-DCOMPILER_PATH=${CMAKE_CXX_COMPILER}"
            "-DCOMPILER_ID=${CMAKE_CXX_COMPILER_ID}"
            "-DSTD_INC_DIRS=${KEEL_STD_INC_JOINED}"
            "-DCMAKE_BINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckHeaderPurity.cmake"
    )
endif()
