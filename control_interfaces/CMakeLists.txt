cmake_minimum_required(VERSION 3.8)
project(control_interfaces)

find_package(ament_cmake REQUIRED)

find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/DesiredDirection.msg"
  "msg/QuaternionDebug.msg"
  "msg/NeuralNetworkDebug.msg"
  "msg/NeuralNetworkDebugV2.msg"
  "msg/NeuralNetworkDebugV3.msg"
  "msg/ExtendedTrajectorySetpoint.msg"
  "msg/ExtendedTrajectorySetpointV2.msg"
  "msg/RVFLNeuralNetworkDebug.msg"
  DEPENDENCIES
    std_msgs
    geometry_msgs
)

ament_package()
