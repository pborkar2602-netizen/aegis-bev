cmake_minimum_required(VERSION 3.16)
project(aegis_bev_ros LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)

add_library(aegis_bev_component SHARED
  src/aegis_bev_node.cpp
)
target_include_directories(aegis_bev_component PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
ament_target_dependencies(aegis_bev_component
  rclcpp
  rclcpp_components
  sensor_msgs
  nav_msgs
  geometry_msgs
)

rclcpp_components_register_node(aegis_bev_component
  PLUGIN "aegis_bev_ros::AegisBevNode"
  EXECUTABLE aegis_bev_node
)

install(TARGETS aegis_bev_component
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_aegis_bev_ros test/test_node_lifecycle.cpp)
  target_link_libraries(test_aegis_bev_ros aegis_bev_component)
endif()

ament_package()
