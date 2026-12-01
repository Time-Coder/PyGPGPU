"""CL function signatures: the `cl_khr_command_buffer` family.

Built from the Khronos headers (`cl_ext.h`, OpenCL 3.1.2 finalized the core
extension; mutable dispatch stays 0.9.5 beta). The entry points are NOT in the
ICD loader's dispatch table -- an extension's functions are fetched per platform
through `clGetExtensionFunctionAddressForPlatform`, so the driver cannot bind
them at import time the way it binds the core entry points. The executor binds
them lazily per platform (`CL.extension_function_for`), which is also what
makes the capability probe honest: a runtime without the extension answers
None there, and the graph path refuses with the device's extension list named
rather than an AttributeError from a missing symbol.
"""
from ctypes import (
    Structure, c_void_p, c_size_t, c_uint, POINTER
)
from typing import Any, Dict

from .cltypes import (
    cl_kernel, cl_command_queue, cl_uint, cl_int,
    ptr_size_t, ptr_cl_event, ErrorCode
)


# The KHR extension's own handle types (cl_ext.h): pointers to opaque structs,
# the same spelling every other handle uses.
cl_command_buffer_khr = c_void_p
cl_mutable_command_khr = c_void_p
cl_sync_point_khr = c_uint

ptr_cl_command_buffer_khr = POINTER(cl_command_buffer_khr)
ptr_cl_mutable_command_khr = POINTER(cl_mutable_command_khr)
ptr_cl_sync_point_khr = POINTER(cl_sync_point_khr)
ptr_cl_command_queue = POINTER(cl_command_queue)


# cl_command_buffer_flags_khr
CL_COMMAND_BUFFER_SIMULTANEOUS_USE_KHR = (1 << 0)
CL_COMMAND_BUFFER_MUTABLE_KHR = (1 << 1)

# cl_device_info
CL_DEVICE_COMMAND_BUFFER_CAPABILITIES_KHR = 0x12A9

# cl_device_command_buffer_capabilities_khr - bitfield
CL_COMMAND_BUFFER_CAPABILITY_KERNEL_PRINTF_KHR = (1 << 0)
CL_COMMAND_BUFFER_CAPABILITY_DEVICE_SIDE_ENQUEUE_KHR = (1 << 1)
CL_COMMAND_BUFFER_CAPABILITY_SIMULTANEOUS_USE_KHR = (1 << 2)

# cl_mutable_dispatch_fields_khr - bitfield
CL_MUTABLE_DISPATCH_GLOBAL_OFFSET_KHR = (1 << 0)
CL_MUTABLE_DISPATCH_GLOBAL_SIZE_KHR = (1 << 1)
CL_MUTABLE_DISPATCH_LOCAL_SIZE_KHR = (1 << 2)
CL_MUTABLE_DISPATCH_ARGUMENTS_KHR = (1 << 3)
CL_MUTABLE_DISPATCH_EXEC_INFO_KHR = (1 << 4)

# cl_command_buffer_update_type_khr
CL_STRUCTURE_TYPE_MUTABLE_DISPATCH_CONFIG_KHR = 0

# cl_command_buffer_state_khr
CL_COMMAND_BUFFER_STATE_RECORDING_KHR = 0
CL_COMMAND_BUFFER_STATE_EXECUTABLE_KHR = 1
CL_COMMAND_BUFFER_STATE_FINALIZED_KHR = 2


class _MutableDispatchArg(Structure):
    _fields_ = [
        ("arg_index", cl_uint),
        ("arg_size", c_size_t),
        ("arg_value", c_void_p),
    ]


class _MutableDispatchConfig(Structure):
    """`cl_mutable_dispatch_config_khr`, field order per the Khronos header.

    The chain head (`type`, `next`) precedes `command`: the mutable-dispatch
    spec's structure-pointer chaining was settled with the config carrying its
    own `cl_command_buffer_structure_type_khr` first.
    """
    _fields_ = [
        ("type", cl_uint),
        ("next", c_void_p),
        ("command", cl_mutable_command_khr),
        ("num_args", cl_uint),
        ("num_svm_args", cl_uint),
        ("num_exec_infos", cl_uint),
        ("work_dim", cl_uint),
        ("arg_list", POINTER(_MutableDispatchArg)),
        ("arg_svm_list", POINTER(_MutableDispatchArg)),
        ("exec_info_list", c_void_p),
        ("global_work_offset", ptr_size_t),
        ("global_work_size", ptr_size_t),
        ("local_work_size", ptr_size_t),
    ]


# The real names the executor and the tests import.
cl_mutable_dispatch_arg_khr = _MutableDispatchArg
cl_mutable_dispatch_config_khr = _MutableDispatchConfig

ptr_cl_mutable_dispatch_arg_khr = POINTER(_MutableDispatchArg)
ptr_cl_mutable_dispatch_config_khr = POINTER(_MutableDispatchConfig)
ptr_ptr_void = POINTER(c_void_p)


# The extension's own error code (one only: the shared core errors are named
# per entry through clinfo_errors like every other table).
INVALID_COMMAND_BUFFER_KHR = ("cl_khr_command_buffer: the command_buffer is "
                              "not a valid command-buffer object, or is not "
                              "in a state that allows the operation")
INVALID_MUTABLE_COMMAND_KHR = ("cl_khr_command_buffer_mutable_dispatch: the "
                               "mutable_command is not a valid mutable "
                               "command object or does not belong to "
                               "command_buffer")
INCOMPATIBLE_COMMAND_QUEUE_KHR = ("cl_khr_command_buffer: commands could not "
                                  "be enqueued as the command queues are "
                                  "not compatible with the command-buffer")


# Command-buffer entry points carry no `errcode_ret` convention of their own
# except clCreateCommandBufferKHR; the rest answer an error code, so the
# driver's own error check (restype == cl_int) covers them once the table
# carries the messages under the keys the runtime can return.
COMMAND_BUFFER_ERRORS: Dict[ErrorCode, str] = {
    ErrorCode.CL_INVALID_VALUE: "cl_khr_command_buffer: a parameter is not a valid value.",
    ErrorCode.CL_INVALID_COMMAND_BUFFER_KHR: INVALID_COMMAND_BUFFER_KHR,
    ErrorCode.CL_INVALID_SYNC_POINT_WAIT_LIST_KHR: (
        "cl_khr_command_buffer: sync_point_wait_list is NULL and num_sync_points_in_wait_list > 0, "
        "or a sync point is used by more than one command, or the wait list forms a cycle."),
    ErrorCode.CL_INCOMPATIBLE_COMMAND_QUEUE_KHR: INCOMPATIBLE_COMMAND_QUEUE_KHR,
    ErrorCode.CL_INVALID_MUTABLE_COMMAND_KHR: INVALID_MUTABLE_COMMAND_KHR,
    ErrorCode.CL_OUT_OF_RESOURCES: "there is a failure to allocate resources required by the OpenCL implementation on the device.",
    ErrorCode.CL_OUT_OF_HOST_MEMORY: "there is a failure to allocate resources required by the OpenCL implementation on the host.",
    ErrorCode.CL_INVALID_OPERATION: "cl_khr_command_buffer: the operation is not valid for the command-buffer's current state.",
}


SIGNATURES:Dict[str, Any] = {
    # cl_command_buffer_khr clCreateCommandBufferKHR(cl_uint num_queues,
    #     const cl_command_queue* queues,
    #     const cl_command_buffer_properties_khr* properties, cl_int* errcode_ret);
    "clCreateCommandBufferKHR": {
        "args": {
            "num_queues": cl_uint,
            "queues": ptr_cl_command_queue,
            "properties": c_void_p,
            "errcode_ret": POINTER(cl_int),
        },
        "restype": cl_command_buffer_khr,
        "errors": COMMAND_BUFFER_ERRORS,
    },

    # cl_int clFinalizeCommandBufferKHR(cl_command_buffer_khr command_buffer);
    "clFinalizeCommandBufferKHR": {
        "args": {"command_buffer": cl_command_buffer_khr},
        "restype": cl_int,
        "errors": COMMAND_BUFFER_ERRORS,
    },

    # cl_int clReleaseCommandBufferKHR(cl_command_buffer_khr command_buffer);
    "clReleaseCommandBufferKHR": {
        "args": {"command_buffer": cl_command_buffer_khr},
        "restype": cl_int,
        "errors": COMMAND_BUFFER_ERRORS,
    },

    # cl_int clEnqueueCommandBufferKHR(cl_uint num_queues,
    #     cl_command_queue* queues, cl_command_buffer_khr command_buffer,
    #     cl_uint num_events_in_wait_list, const cl_event* event_wait_list,
    #     cl_event* event);
    "clEnqueueCommandBufferKHR": {
        "args": {
            "num_queues": cl_uint,
            "queues": ptr_cl_command_queue,
            "command_buffer": cl_command_buffer_khr,
            "num_events_in_wait_list": cl_uint,
            "event_wait_list": ptr_cl_event,
            "event": ptr_cl_event,
        },
        "restype": cl_int,
        "errors": COMMAND_BUFFER_ERRORS,
    },

    # cl_int clCommandNDRangeKernelKHR(cl_command_buffer_khr command_buffer,
    #     cl_command_queue command_queue, const cl_command_properties_khr* properties,
    #     cl_kernel kernel, cl_uint work_dim, const size_t* global_work_offset,
    #     const size_t* global_work_size, const size_t* local_work_size,
    #     cl_uint num_sync_points_in_wait_list, const cl_sync_point_khr* sync_point_wait_list,
    #     cl_sync_point_khr* sync_point, cl_mutable_command_khr* mutable_handle);
    "clCommandNDRangeKernelKHR": {
        "args": {
            "command_buffer": cl_command_buffer_khr,
            "command_queue": cl_command_queue,
            "properties": c_void_p,
            "kernel": cl_kernel,
            "work_dim": cl_uint,
            "global_work_offset": ptr_size_t,
            "global_work_size": ptr_size_t,
            "local_work_size": ptr_size_t,
            "num_sync_points_in_wait_list": cl_uint,
            "sync_point_wait_list": ptr_cl_sync_point_khr,
            "sync_point": ptr_cl_sync_point_khr,
            "mutable_handle": ptr_cl_mutable_command_khr,
        },
        "restype": cl_int,
        "errors": COMMAND_BUFFER_ERRORS,
    },

    # cl_int clCommandBarrierWithWaitListKHR(cl_command_buffer_khr command_buffer,
    #     cl_command_queue command_queue, const cl_command_properties_khr* properties,
    #     cl_uint num_sync_points_in_wait_list, const cl_sync_point_khr* sync_point_wait_list,
    #     cl_sync_point_khr* sync_point, cl_mutable_command_khr* mutable_handle);
    "clCommandBarrierWithWaitListKHR": {
        "args": {
            "command_buffer": cl_command_buffer_khr,
            "command_queue": cl_command_queue,
            "properties": c_void_p,
            "num_sync_points_in_wait_list": cl_uint,
            "sync_point_wait_list": ptr_cl_sync_point_khr,
            "sync_point": ptr_cl_sync_point_khr,
            "mutable_handle": ptr_cl_mutable_command_khr,
        },
        "restype": cl_int,
        "errors": COMMAND_BUFFER_ERRORS,
    },

    # cl_int clUpdateMutableCommandsKHR(cl_command_buffer_khr command_buffer,
    #     cl_uint num_configs, const cl_command_buffer_update_type_khr* config_types,
    #     const void** configs);   [cl_khr_command_buffer_mutable_dispatch]
    "clUpdateMutableCommandsKHR": {
        "args": {
            "command_buffer": cl_command_buffer_khr,
            "num_configs": cl_uint,
            "config_types": POINTER(cl_uint),
            "configs": ptr_ptr_void,
        },
        "restype": cl_int,
        "errors": COMMAND_BUFFER_ERRORS,
    },

    # cl_int clGetCommandBufferInfoKHR(cl_command_buffer_khr command_buffer,
    #     cl_command_buffer_info_khr param_name, size_t param_value_size,
    #     void* param_value, size_t* param_value_size_ret);
    "clGetCommandBufferInfoKHR": {
        "args": {
            "command_buffer": cl_command_buffer_khr,
            "param_name": cl_uint,
            "param_value_size": c_size_t,
            "param_value": c_void_p,
            "param_value_size_ret": POINTER(c_size_t),
        },
        "restype": cl_int,
        "errors": COMMAND_BUFFER_ERRORS,
    },
}
