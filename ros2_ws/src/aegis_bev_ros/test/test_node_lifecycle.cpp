#include <gtest/gtest.h>
#include "rclcpp/rclcpp.hpp"

TEST(AegisBevRosTest, IntraProcessNodeLifecycle) {
    rclcpp::init(0, nullptr);
    rclcpp::NodeOptions opts;
    opts.use_intra_process_comms(true);
    auto node = std::make_shared<rclcpp::Node>("aegis_bev_test_probe", opts);
    EXPECT_TRUE(node->get_node_options().use_intra_process_comms());
    rclcpp::shutdown();
}
