#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "geometry_msgs/msg/twist_stamped.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "sensor_msgs/msg/imu.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"

namespace aegis_bev_ros {

namespace {

inline double stamp_to_sec(const builtin_interfaces::msg::Time& t) {
    return static_cast<double>(t.sec) + 1e-9 * static_cast<double>(t.nanosec);
}

struct ImuPacket {
    double t_sec;
    float wx, wy, wz;
    float ax, ay, az;
};

struct CamPacket {
    double t_sec;
    uint32_t height, width;
    std::vector<uint8_t> bgr_or_rgb;
};

struct PointXYZI {
    float x, y, z, intensity;
};

// Parse standard XYZ / XYZI PointCloud2 buffers without pcl_conversions overhead
std::vector<PointXYZI> parse_pointcloud2(const sensor_msgs::msg::PointCloud2& msg) {
    int32_t off_x = -1, off_y = -1, off_z = -1, off_i = -1;
    for (const auto& f : msg.fields) {
        if (f.name == "x") off_x = static_cast<int32_t>(f.offset);
        else if (f.name == "y") off_y = static_cast<int32_t>(f.offset);
        else if (f.name == "z") off_z = static_cast<int32_t>(f.offset);
        else if (f.name == "intensity") off_i = static_cast<int32_t>(f.offset);
    }
    if (off_x < 0 || off_y < 0 || off_z < 0 || msg.point_step < 12) {
        return {};
    }

    const size_t n_pts = static_cast<size_t>(msg.width) * static_cast<size_t>(msg.height);
    std::vector<PointXYZI> out;
    out.reserve(n_pts);
    const uint8_t* base = msg.data.data();

    for (size_t i = 0; i < n_pts; ++i) {
        const uint8_t* ptr = base + i * msg.point_step;
        PointXYZI p{};
        std::memcpy(&p.x, ptr + off_x, sizeof(float));
        std::memcpy(&p.y, ptr + off_y, sizeof(float));
        std::memcpy(&p.z, ptr + off_z, sizeof(float));
        if (off_i >= 0) {
            std::memcpy(&p.intensity, ptr + off_i, sizeof(float));
        }
        if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)) {
            out.push_back(p);
        }
    }
    return out;
}

}  // namespace

class AegisBevNode final : public rclcpp::Node {
public:
    explicit AegisBevNode(const rclcpp::NodeOptions& options)
        : Node("aegis_bev_node", options) {
        declare_parameter<double>("sweep_duration_sec", 0.10);
        declare_parameter<double>("max_cam_skew_sec", 0.05);
        sweep_duration_sec_ = get_parameter("sweep_duration_sec").as_double();
        max_cam_skew_sec_ = get_parameter("max_cam_skew_sec").as_double();

        auto sensor_qos = rclcpp::SensorDataQoS();

        imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
            "/imu/data", sensor_qos,
            [this](sensor_msgs::msg::Imu::ConstSharedPtr msg) { on_imu(std::move(msg)); });

        lidar_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
            "/lidar/points", sensor_qos,
            [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) { on_lidar(std::move(msg)); });

        cam_sub_ = create_subscription<sensor_msgs::msg::Image>(
            "/cam_0/image_raw", sensor_qos,
            [this](sensor_msgs::msg::Image::ConstSharedPtr msg) { on_camera(std::move(msg)); });

        occ_pub_ = create_publisher<nav_msgs::msg::OccupancyGrid>("/aegis_bev/occupancy_grid", 10);
        decalib_pub_ = create_publisher<geometry_msgs::msg::TwistStamped>("/aegis_bev/se3_drift_twist", 10);

        RCLCPP_INFO(get_logger(), "AegisBevNode initialized (intra_process=%s, sweep=%.3fs)",
                    get_node_options().use_intra_process_comms() ? "true" : "false",
                    sweep_duration_sec_);
    }

private:
    void on_imu(sensor_msgs::msg::Imu::ConstSharedPtr msg) {
        ImuPacket pkt{
            stamp_to_sec(msg->header.stamp),
            static_cast<float>(msg->angular_velocity.x),
            static_cast<float>(msg->angular_velocity.y),
            static_cast<float>(msg->angular_velocity.z),
            static_cast<float>(msg->linear_acceleration.x),
            static_cast<float>(msg->linear_acceleration.y),
            static_cast<float>(msg->linear_acceleration.z)
        };
        std::lock_guard<std::mutex> lock(imu_mutex_);
        imu_ring_.push_back(pkt);
        while (imu_ring_.size() > 1024) {
            imu_ring_.pop_front();
        }
    }

    void on_camera(sensor_msgs::msg::Image::ConstSharedPtr msg) {
        CamPacket pkt{stamp_to_sec(msg->header.stamp), msg->height, msg->width, msg->data};
        std::lock_guard<std::mutex> lock(cam_mutex_);
        cam_ring_.push_back(std::move(pkt));
        while (cam_ring_.size() > 32) {
            cam_ring_.pop_front();
        }
    }

    std::vector<ImuPacket> slice_imu_window(double t_start, double t_end) {
        std::lock_guard<std::mutex> lock(imu_mutex_);
        std::vector<ImuPacket> win;
        for (const auto& s : imu_ring_) {
            if (s.t_sec >= (t_start - 0.01) && s.t_sec <= (t_end + 0.01)) {
                win.push_back(s);
            }
        }
        return win;
    }

    bool find_nearest_camera(double t_target, CamPacket& out_cam) {
        std::lock_guard<std::mutex> lock(cam_mutex_);
        double best_dt = max_cam_skew_sec_;
        bool found = false;
        for (const auto& c : cam_ring_) {
            const double dt = std::abs(c.t_sec - t_target);
            if (dt <= best_dt) {
                best_dt = dt;
                out_cam = c;
                found = true;
            }
        }
        return found;
    }

    void on_lidar(sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) {
        const double t_end = stamp_to_sec(msg->header.stamp);
        const double t_start = t_end - sweep_duration_sec_;

        const auto imu_win = slice_imu_window(t_start, t_end);
        CamPacket cam_frame{};
        const bool has_cam = find_nearest_camera(t_end, cam_frame);
        const auto pts = parse_pointcloud2(*msg);

        auto grid_msg = std::make_unique<nav_msgs::msg::OccupancyGrid>();
        grid_msg->header = msg->header;
        grid_msg->info.resolution = 0.20f;
        grid_msg->info.width = 256;
        grid_msg->info.height = 256;
        grid_msg->info.origin.position.x = -25.6;
        grid_msg->info.origin.position.y = -25.6;
        grid_msg->data.assign(256 * 256, -1);

        // Mark direct LiDAR hits when running in CPU-fallback mode (or TensorRT engine when linked)
        for (const auto& p : pts) {
            if (p.z < -0.5f || p.z > 1.5f) continue;
            const int32_t ix = static_cast<int32_t>(std::floor((p.x + 25.6f) / 0.20f));
            const int32_t iy = static_cast<int32_t>(std::floor((p.y + 25.6f) / 0.20f));
            if (ix >= 0 && ix < 256 && iy >= 0 && iy < 256) {
                grid_msg->data[static_cast<size_t>(iy) * 256 + ix] = 100;
            }
        }

        auto twist_msg = std::make_unique<geometry_msgs::msg::TwistStamped>();
        twist_msg->header = msg->header;
        if (!imu_win.empty()) {
            twist_msg->twist.angular.x = imu_win.back().wx;
            twist_msg->twist.angular.y = imu_win.back().wy;
            twist_msg->twist.angular.z = imu_win.back().wz;
        }
        (void)has_cam;

        occ_pub_->publish(std::move(grid_msg));
        decalib_pub_->publish(std::move(twist_msg));
    }

    double sweep_duration_sec_ = 0.10;
    double max_cam_skew_sec_ = 0.05;

    std::mutex imu_mutex_;
    std::deque<ImuPacket> imu_ring_;
    std::mutex cam_mutex_;
    std::deque<CamPacket> cam_ring_;

    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr lidar_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr cam_sub_;
    rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr occ_pub_;
    rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr decalib_pub_;
};

}  // namespace aegis_bev_ros

RCLCPP_COMPONENTS_REGISTER_NODE(aegis_bev_ros::AegisBevNode)
