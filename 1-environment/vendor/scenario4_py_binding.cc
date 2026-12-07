/*
 * # scenario4_py_binding.cc
 *
 * ## Purpose
 * Expose the native shared memory structures to Python.
 *
 * ## Connections
 * CMake builds it as `ns3ai_scenario4_py`. `scenario4_collect.py` imports
 * the module and the C++ scenario shares the corresponding structures.
 *
 * ## Expected result
 * A Python extension that reads observations and sends actions to the
 * simulator.
 *
 */

/*
 * scenario4_py_binding.cc
 * =======================
 * Pybind11 Python binding for Scenario 4 ns3-ai shared memory structs.
 *
 * Exposes:
 *   ScenEnvStruct    (C++ → Python)  — 18 float[16] arrays + step/done
 *   ScenActionStruct (Python → C++)  — schedule_id, assignment_id, ofdma_enabled
 *   Ns3AiMsgInterfaceImpl<ScenEnvStruct, ScenActionStruct>
 */

#include <ns3/ns3-ai-msg-interface.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <vector>

namespace py = pybind11;

static constexpr uint32_t S4_NUM_STA = 16;

struct ScenEnvStruct {
    float    bsr_queue_index  [S4_NUM_STA];
    float    airtime_used     [S4_NUM_STA];
    float    fcs_errors       [S4_NUM_STA];
    float    rx_fragments     [S4_NUM_STA];
    float    last_rx_ts       [S4_NUM_STA];
    float    awake_time       [S4_NUM_STA];
    float    sleep_time       [S4_NUM_STA];
    float    duty_cycle       [S4_NUM_STA];
    float    packets_tx       [S4_NUM_STA];
    float    d_airtime        [S4_NUM_STA];
    float    d_awake          [S4_NUM_STA];
    float    d_sleep          [S4_NUM_STA];
    float    d_packets_tx     [S4_NUM_STA];
    float    queue_size_bytes [S4_NUM_STA];
    float    d_bytes_tx       [S4_NUM_STA];
    float    d_energy         [S4_NUM_STA];
    float    d_mpdu_drops     [S4_NUM_STA];
    float    device_class     [S4_NUM_STA]; // 0=IoT,1=Camera,2=Voice,3=Streamer
    uint32_t step;
    float    done;
};

struct ScenActionStruct {
    uint32_t schedule_id;
    uint32_t assignment_id;
    uint32_t ofdma_enabled;
};

using MsgImpl = ns3::Ns3AiMsgInterfaceImpl<ScenEnvStruct, ScenActionStruct>;

// Helper: copy C array to std::vector<float>
template<uint32_t N>
std::vector<float> arr_to_vec(const float* arr) {
    return std::vector<float>(arr, arr + N);
}

// Helper: copy std::vector<float> to C array
template<uint32_t N>
void vec_to_arr(float* arr, const std::vector<float>& v) {
    uint32_t n = v.size() < N ? v.size() : N;
    for (uint32_t i = 0; i < n; i++) arr[i] = v[i];
}

#define FLOAT_ARR_PROP(FIELD) \
    .def_property(#FIELD, \
        [](const ScenEnvStruct& s) { return arr_to_vec<S4_NUM_STA>(s.FIELD); }, \
        [](ScenEnvStruct& s, const std::vector<float>& v) { vec_to_arr<S4_NUM_STA>(s.FIELD, v); })

PYBIND11_MODULE(ns3ai_scenario4_py, m)
{
    py::class_<ScenEnvStruct>(m, "PyScenEnvStruct")
        .def(py::init<>())
        FLOAT_ARR_PROP(bsr_queue_index)
        FLOAT_ARR_PROP(airtime_used)
        FLOAT_ARR_PROP(fcs_errors)
        FLOAT_ARR_PROP(rx_fragments)
        FLOAT_ARR_PROP(last_rx_ts)
        FLOAT_ARR_PROP(awake_time)
        FLOAT_ARR_PROP(sleep_time)
        FLOAT_ARR_PROP(duty_cycle)
        FLOAT_ARR_PROP(packets_tx)
        FLOAT_ARR_PROP(d_airtime)
        FLOAT_ARR_PROP(d_awake)
        FLOAT_ARR_PROP(d_sleep)
        FLOAT_ARR_PROP(d_packets_tx)
        FLOAT_ARR_PROP(queue_size_bytes)
        FLOAT_ARR_PROP(d_bytes_tx)
        FLOAT_ARR_PROP(d_energy)
        FLOAT_ARR_PROP(d_mpdu_drops)
        FLOAT_ARR_PROP(device_class)
        .def_readwrite("step", &ScenEnvStruct::step)
        .def_readwrite("done", &ScenEnvStruct::done);

    py::class_<ScenActionStruct>(m, "PyScenActionStruct")
        .def(py::init<>())
        .def_readwrite("schedule_id",   &ScenActionStruct::schedule_id)
        .def_readwrite("assignment_id", &ScenActionStruct::assignment_id)
        .def_readwrite("ofdma_enabled", &ScenActionStruct::ofdma_enabled);

    py::class_<MsgImpl>(m, "Ns3AiMsgInterfaceImpl")
        .def(py::init<bool, bool, bool, uint32_t,
                      const char*, const char*, const char*, const char*>())
        .def("PyRecvBegin",      &MsgImpl::PyRecvBegin)
        .def("PyRecvEnd",        &MsgImpl::PyRecvEnd)
        .def("PySendBegin",      &MsgImpl::PySendBegin)
        .def("PySendEnd",        &MsgImpl::PySendEnd)
        .def("PyGetFinished",    &MsgImpl::PyGetFinished)
        .def("GetCpp2PyStruct",  &MsgImpl::GetCpp2PyStruct,
             py::return_value_policy::reference)
        .def("GetPy2CppStruct",  &MsgImpl::GetPy2CppStruct,
             py::return_value_policy::reference);
}
