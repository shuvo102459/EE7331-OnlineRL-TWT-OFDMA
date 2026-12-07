# # CMakeLists.txt
#
# ## Purpose
# Register the simulator scenario and Python binding with ns-3.
#
# ## Connections
# The parent project includes this file. Its targets are used by the
# native scenario and `scenario4_collect.py`.
#
# ## Expected result
# Build targets for the scenario and `ns3ai_scenario4_py`.
#

# ---------------------------------------------------------------------------
# CMakeLists.txt -- registers this study's two native targets with ns-3.
#
# There are two, and leaving either out is a common way to get stuck:
#
#   1. the simulation scenario itself, an ns-3 program; and
#   2. ns3ai_scenario4_py, the pybind11 module that lets the Python agent read
#      and write the shared-memory structs the scenario exposes. Training
#      cannot start without it -- scenario4_collect.py imports it by name.
#
# To use this file, clone the repository into the twt examples directory and
# add one line to the CMakeLists.txt beside it:
#
#     add_subdirectory(EE7331-OnlineRL-TWT-OFDMA)
#
# then build from the ns-3 root:
#
#     ./ns3 build twt_ofdma_online_simulation ns3ai_scenario4_py
#
# The reported results were produced with the scenario copied into scratch/
# instead, which is the path README.md section 3 documents; both work.
# ---------------------------------------------------------------------------

# -- 1. the scenario ---------------------------------------------------------
build_lib_example(
    NAME twt_ofdma_online_simulation
    SOURCE_FILES twt-ofdma-online-simulation.cc
    LIBRARIES_TO_LINK
        ${libai} ${libwifi} ${libnetwork} ${libinternet} ${libapplications}
        ${libenergy} ${libmobility} ${libflow-monitor} ${libcore} ${libstats}
        ${libpropagation} ${libspectrum}
)

# -- 2. the Python binding ---------------------------------------------------
# The .so is written into 1-environment/vendor/, which is the directory
# scenario4_collect.py puts on sys.path before anything else. Building it here
# is what makes this repository self-contained: without this target the import
# only succeeds on a machine that happens to have the module built elsewhere.
pybind11_add_module(ns3ai_scenario4_py
    1-environment/vendor/scenario4_py_binding.cc)

target_include_directories(ns3ai_scenario4_py PRIVATE
    ${PROJECT_SOURCE_DIR}/contrib/ai/model/msg-interface
)

target_link_libraries(ns3ai_scenario4_py PRIVATE ${libai})

set_target_properties(ns3ai_scenario4_py PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY
        ${CMAKE_CURRENT_SOURCE_DIR}/1-environment/vendor
)
