#include <memory>

#include <chrono>
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/string.hpp"
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <px4_msgs/msg/offboard_control_mode.hpp>
#include <px4_msgs/msg/vehicle_command.hpp>
#include <px4_msgs/msg/vehicle_control_mode.hpp>
#include <px4_msgs/msg/trajectory_setpoint.hpp>
#include <px4_msgs/msg/vehicle_odometry.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <control_interfaces/msg/desired_direction.hpp>
#include <control_interfaces/msg/neural_network_debug_v2.hpp>
#include <control_interfaces/msg/quaternion_debug.hpp>
#include <px4_msgs/msg/vehicle_torque_setpoint.hpp>
#include <px4_msgs/msg/vehicle_thrust_setpoint.hpp>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <limits>

using namespace std::chrono_literals;
using namespace px4_msgs::msg;
using namespace Eigen;
using namespace std;
using namespace geometry_msgs::msg;
using namespace control_interfaces::msg;

using std::placeholders::_1;

class AttitudeControl : public rclcpp::Node
{
public:
    AttitudeControl()
        : Node("attitude_control")
    {

        // ------------------------------------------------- //
        // Parámetros del sistema

        this->declare_parameter<std::vector<double>>(
            "gains_attitude.kq",
            {0.0, 0.0, 0.0});

        this->declare_parameter<std::vector<double>>(
            "gains_attitude.ko",
            {0.0, 0.0, 0.0});

        this->declare_parameter<std::vector<double>>(
            "max_torque",
            {1.0, 1.0, 1.0});

        this->declare_parameter<std::vector<double>>(
            "inertia",
            {0.0216666667, 0.0216666667, 0.0400000000});

        this->declare_parameter<double>("inertia_psi_scale", 1.0);

        this->declare_parameter<std::vector<double>>("nn.P_1", {10.0, 10.0});
        this->declare_parameter<std::vector<double>>("nn.P_2", {10.0, 10.0});
        this->declare_parameter<std::vector<double>>("nn.Q_1", {2.5e-5, 2.5e-5});
        this->declare_parameter<std::vector<double>>("nn.Q_2", {5.0e-6, 5.0e-6});
        this->declare_parameter<std::vector<double>>("nn.eta", {0.6, 0.5});
        this->declare_parameter<double>("nn.R_1", 2.5e-6);
        this->declare_parameter<double>("nn.R_2", 5.0e-7);
        this->declare_parameter<double>("nn.b_psi_1", 0.05);
        this->declare_parameter<double>("nn.b_psi_2", 0.05);
        this->declare_parameter<double>("nn.dt", 0.005);
        this->declare_parameter<bool>("nn.u_nn_s", false);
        this->declare_parameter<bool>("nn.freeze_weights", false);
        this->declare_parameter<std::vector<double>>("nn.lambda_chi", {0.65, 0.65});
        this->declare_parameter<std::vector<double>>("nn.k_pd", {100.0, 20.0});
        this->declare_parameter<double>("T_u", 5.0);

        auto kq_param = this->get_parameter("gains_attitude.kq").as_double_array();
        auto ko_param = this->get_parameter("gains_attitude.ko").as_double_array();
        auto max_torque_ = this->get_parameter("max_torque").as_double_array();
        auto inertia_param = this->get_parameter("inertia").as_double_array();
        inertia_psi_scale = clamp_inertia_psi_scale(this->get_parameter("inertia_psi_scale").as_double());

        auto P_1_param = this->get_parameter("nn.P_1").as_double_array();
        auto P_2_param = this->get_parameter("nn.P_2").as_double_array();
        auto Q_1_param = this->get_parameter("nn.Q_1").as_double_array();
        auto Q_2_param = this->get_parameter("nn.Q_2").as_double_array();
        auto eta_param = this->get_parameter("nn.eta").as_double_array();
        R_1_k = this->get_parameter("nn.R_1").as_double();
        R_2_k = this->get_parameter("nn.R_2").as_double();
        b_psi_1 = this->get_parameter("nn.b_psi_1").as_double();
        b_psi_2 = this->get_parameter("nn.b_psi_2").as_double();
        dt_nn = this->get_parameter("nn.dt").as_double();
        u_nn_s = this->get_parameter("nn.u_nn_s").as_bool();
        freeze_weights = this->get_parameter("nn.freeze_weights").as_bool();
        auto lambda_chi_param = this->get_parameter("nn.lambda_chi").as_double_array();
        auto k_pd_param = this->get_parameter("nn.k_pd").as_double_array();
        T_u = this->get_parameter("T_u").as_double();

        // Asignación de parámetros a constantes del sistema

        K_q << -static_cast<double>(kq_param[0]), 0, 0,
            0, -static_cast<double>(kq_param[1]), 0,
            0, 0, -static_cast<double>(kq_param[2]);

        K_o << -static_cast<double>(ko_param[0]), 0, 0,
            0, -static_cast<double>(ko_param[1]), 0,
            0, 0, -static_cast<double>(ko_param[2]);

        max_torque << static_cast<double>(max_torque_[0]),
            static_cast<double>(max_torque_[1]),
            static_cast<double>(max_torque_[2]);

        set_inertia_matrix(inertia_param);

        eta << eta_param[0], eta_param[1];
        lambda_chi << lambda_chi_param[0], lambda_chi_param[1];
        k_pd << k_pd_param[0], k_pd_param[1];

        P_1_k << P_1_param[0], 0.0, 0.0, P_1_param[1];
        P_2_k << P_2_param[0], 0.0, 0.0, P_2_param[1];
        P_1_kM1 = P_1_k;
        P_2_kM1 = P_2_k;

        Q_1_k << Q_1_param[0], 0.0, 0.0, Q_1_param[1];
        Q_2_k << Q_2_param[0], 0.0, 0.0, Q_2_param[1];

        W_1_kM1 << 100.0, 0.0;
        W_1_k = W_1_kM1;
        W_2_kM1 << 10.0, 0.0;
        W_2_k = W_2_kM1;

        // Impresión de parámetros en terminal para verificar que sean los correctos

        RCLCPP_INFO(this->get_logger(), "Kq: [%.2f, %.2f, %.2f]", K_q(0, 0),
                    K_q(1, 1),
                    K_q(2, 2));

        RCLCPP_INFO(this->get_logger(), "Ko: [%.2f, %.2f, %.2f]", K_o(0, 0),
                    K_o(1, 1),
                    K_o(2, 2));
        RCLCPP_INFO(this->get_logger(), "Max torque: [%.2f, %.2f, %.2f]", max_torque(0),
                    max_torque(1),
                    max_torque(2));
        RCLCPP_INFO(this->get_logger(), "Inertia J: [%.6f, %.6f, %.6f] (inertia_psi_scale: %.4f)",
                    J(0, 0),
                    J(1, 1),
                    J(2, 2),
                    inertia_psi_scale);
        RCLCPP_INFO(this->get_logger(), "Yaw RHONN P_1: [%.2f, %.2f], P_2: [%.2f, %.2f]",
                    P_1_k(0, 0), P_1_k(1, 1), P_2_k(0, 0), P_2_k(1, 1));
        RCLCPP_INFO(this->get_logger(), "Yaw RHONN Q_1: [%.8f, %.8f], Q_2: [%.8f, %.8f]",
                    Q_1_k(0, 0), Q_1_k(1, 1), Q_2_k(0, 0), Q_2_k(1, 1));
        RCLCPP_INFO(this->get_logger(), "Yaw RHONN R_1: %.8f, R_2: %.8f, eta: [%.4f, %.4f]",
                    R_1_k, R_2_k, eta(0), eta(1));
        RCLCPP_INFO(this->get_logger(), "Yaw RHONN b_psi_1: %.4f, b_psi_2: %.4f, dt: %.4f, lambda_chi: [%.4f, %.4f], u_nn_s: %s",
                    b_psi_1, b_psi_2, dt_nn, lambda_chi(0), lambda_chi(1), u_nn_s ? "true" : "false");

        // ------------------------------------------------- //
        // Declaración de los pubs y subs
        auto px4_qos = rclcpp::QoS(rclcpp::QoSInitialization(RMW_QOS_POLICY_HISTORY_KEEP_LAST, 1));
        px4_qos.best_effort();
        px4_qos.transient_local();

        auto control_qos = rclcpp::QoS(1).best_effort().durability_volatile();

        desired_direction_ =
            this->create_subscription<DesiredDirection>(
                "desired_direction",
                control_qos,
                std::bind(&AttitudeControl::desired_direction_callback, this, _1));

        vehicle_odometry_ =
            this->create_subscription<VehicleOdometry>(
                "/fmu/out/vehicle_odometry",
                px4_qos,
                std::bind(&AttitudeControl::vehicle_odom_callback, this, _1));

        tau_ =
            this->create_publisher<VehicleTorqueSetpoint>(
                "fmu/in/vehicle_torque_setpoint",
                10);

        thrust_ =
            this->create_publisher<VehicleThrustSetpoint>(
                "fmu/in/vehicle_thrust_setpoint",
                10);

        offboard_control_mode_publisher_ =
            this->create_publisher<OffboardControlMode>(
                "/fmu/in/offboard_control_mode",
                10);

        vehicle_command_publisher_ =
            this->create_publisher<VehicleCommand>(
                "/fmu/in/vehicle_command",
                10);

        quaternion_debug_ =
            this->create_publisher<QuaternionDebug>(
                "/quaternion_debug",
                10);

        nn_yaw_debug_pub_ =
            this->create_publisher<NeuralNetworkDebugV2>(
                "nn_yaw_debug",
                10);

        offboard_timer_ =
            this->create_wall_timer(
                100ms,
                std::bind(&AttitudeControl::offboard_timer_callback, this));

        // Callback para parámetros dinámicos
        param_callback_handle_ = this->add_on_set_parameters_callback(
            std::bind(&AttitudeControl::parameters_callback, this, std::placeholders::_1));
        // ------------------------------------------------- //
    }

private:
    static constexpr double kMinInertiaPsiScale = 0.4;
    static constexpr double kMaxInertiaPsiScale = 2.5;

    Matrix3d K_q;
    Matrix3d K_o;
    Matrix3d J;
    Vector3d inertia_nom_{0.0216666667, 0.0216666667, 0.0400000000};
    double inertia_psi_scale{1.0};
    Vector3d max_torque;
    DesiredDirection ud_hat;
    VehicleThrustSetpoint thrust{};
    VehicleTorqueSetpoint tau{};
    Quaterniond q;
    Quaterniond q_d;
    Quaterniond q_e;
    Vector3d Omega;
    int64_t dt{0};
    Vector3d ud_h;
    Vector3d ud_h_d;
    Vector3d Omega_d;
    Vector3d Omega_e;
    Vector3d q_e_v;
    Vector3d tau_control;
    Vector3d tau_norm;
    uint64_t now_us{0};
    double siny_cosp;
    double cosy_cosp;
    double yaw;
    double w_z{0.0};

    double psid;
    double psid_d;

    double den;
    double cp_;
    double sp_;

    double cp;
    double sp;
    double den_two;
    double tau_nn_yaw{0.0};
    double tau_pd_yaw{0.0};

    // Variables RHONN / EKF para yaw
    using SteadyClock = std::chrono::steady_clock;
    SteadyClock::time_point last_rx_time_{};
    uint64_t last_rx_sample_us_{0};
    uint64_t last_processed_sample_us_{0};
    uint64_t timestamp_odom_{0};
    uint64_t rx_count_{0};
    double dt_rx_real_{0.0};
    double dt_px4_rx_{0.0};
    double control_execution_us_{0.0};

    Vector2d H_1_k{Vector2d::Zero()}, H_2_k{Vector2d::Zero()};
    Vector2d K_1_k{Vector2d::Zero()}, K_2_k{Vector2d::Zero()};
    Vector2d W_1_k{Vector2d::Zero()}, W_2_k{Vector2d::Zero()};
    Vector2d W_1_kM1{Vector2d::Zero()}, W_2_kM1{Vector2d::Zero()};
    Matrix2d P_1_k{Matrix2d::Zero()}, P_2_k{Matrix2d::Zero()};
    Matrix2d P_1_kM1{Matrix2d::Zero()}, P_2_kM1{Matrix2d::Zero()};
    Matrix2d Q_1_k{Matrix2d::Zero()}, Q_2_k{Matrix2d::Zero()};
    Vector2d L1{Vector2d::Zero()}, L2{Vector2d::Zero()};
    Matrix2d A1{Matrix2d::Zero()}, A2{Matrix2d::Zero()};
    const Matrix2d I{Matrix2d::Identity()};

    Vector2d eta{Vector2d::Zero()};
    Vector2d lambda_chi{Vector2d::Zero()};
    Vector2d k_pd{Vector2d::Zero()};

    double M_1_k{0.0}, M_2_k{0.0}, R_1_k{2.5e-6}, R_2_k{5.0e-7};
    double eps_1_k{0.0}, eps_2_k{0.0};
    double x_1_k{0.0}, x_2_k{0.0}, x_1_kM1{0.0}, x_2_kM1{0.0};
    double chi_1{0.0}, chi_2{0.0}, S_chi_1{0.0}, S_chi_2{0.0}, S_chi_1_kM1{0.0};
    double chi_1_filtered{0.0}, chi_2_filtered{0.0};
    double chi_1d_k{0.0}, chi_2d_k{0.0}, chi_1d_kM1{0.0}, chi_1d_kM2{0.0};
    double e_1_k{0.0}, e_2_k{0.0}, e_1_kM1{0.0}, e_2_kM1{0.0}, D_k{0.0};
    double f_psi_1_kM1{0.0}, f_psi_2_k{0.0}, e_psi_1_kM2{0.0};
    double delta_k{0.0}, x_psi_2_d_kM1{0.0}, U_psi{0.0};
    double u_neural_raw{0.0}, u_requested{0.0};
    double b_psi_1{0.05}, b_psi_2{0.05}, dt_nn{0.005};
    double t_alpha{0.0}, T_u{5.0}, alpha{0.0};
    rclcpp::Time t_sw{0, 0, RCL_ROS_TIME};
    bool u_nn_s{false};
    bool freeze_weights{false};
    bool sw_flag{false};
    bool sw_flag_prev{false};
    bool yaw_state_initialized_{false};
    double yaw_prev_{0.0}, yaw_unwrapped_{0.0};
    double psid_prev_{0.0}, psid_unwrapped_{0.0};

    NeuralNetworkDebugV2 nn_debug_msg;

    bool DesiredDirection_recived{false};

    rclcpp::TimerBase::SharedPtr offboard_timer_;
    uint64_t offboard_setpoint_counter_{0};
    bool offboard_requested_{false};
    bool direction_received_{false};
    const uint64_t timestamp{static_cast<uint64_t>(this->get_clock()->now().nanoseconds() / 1000)};
    rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_callback_handle_;

    double clamp_inertia_psi_scale(double scale)
    {
        if (scale < kMinInertiaPsiScale)
        {
            RCLCPP_WARN(this->get_logger(),
                        "inertia_psi_scale is too low (%.4f), setting to %.2f",
                        scale, kMinInertiaPsiScale);
            return kMinInertiaPsiScale;
        }
        if (scale > kMaxInertiaPsiScale)
        {
            RCLCPP_WARN(this->get_logger(),
                        "inertia_psi_scale is too high (%.4f), setting to %.2f",
                        scale, kMaxInertiaPsiScale);
            return kMaxInertiaPsiScale;
        }
        return scale;
    }

    void apply_inertia_scaling()
    {
        J = Vector3d(inertia_nom_(0),
                     inertia_nom_(1),
                     inertia_psi_scale * inertia_nom_(2))
                .asDiagonal();
    }

    void set_inertia_matrix(const std::vector<double> &inertia_param)
    {
        inertia_nom_ << inertia_param[0],
            inertia_param[1],
            inertia_param[2];
        apply_inertia_scaling();
    }

    // Actualización de parámetros dinámicos
    rcl_interfaces::msg::SetParametersResult parameters_callback(const std::vector<rclcpp::Parameter> &params)
    {
        rcl_interfaces::msg::SetParametersResult result;
        result.successful = true;

        auto validate_vec3 = [&result](const rclcpp::Parameter &param, bool require_positive = false) -> bool
        {
            if (param.get_type() != rclcpp::ParameterType::PARAMETER_DOUBLE_ARRAY)
            {
                result.successful = false;
                result.reason = "Parameter '" + param.get_name() + "' must be a double array.";
                return false;
            }
            const auto &vec = param.as_double_array();
            if (vec.size() != 3)
            {
                result.successful = false;
                result.reason = "Parameter '" + param.get_name() + "' must have exactly 3 elements.";
                return false;
            }
            if (require_positive && (vec[0] <= 0.0 || vec[1] <= 0.0 || vec[2] <= 0.0))
            {
                result.successful = false;
                result.reason = "Parameter '" + param.get_name() + "' values must be > 0.";
                return false;
            }
            return true;
        };

        auto validate_vec2 = [&result](const rclcpp::Parameter &param,
                                       bool require_nonnegative = false,
                                       bool require_filter_range = false) -> bool
        {
            if (param.get_type() != rclcpp::ParameterType::PARAMETER_DOUBLE_ARRAY)
            {
                result.successful = false;
                result.reason = "Parameter '" + param.get_name() + "' must be a double array.";
                return false;
            }
            const auto &vec = param.as_double_array();
            if (vec.size() != 2)
            {
                result.successful = false;
                result.reason = "Parameter '" + param.get_name() + "' must have exactly 2 elements.";
                return false;
            }
            if (require_nonnegative && (vec[0] < 0.0 || vec[1] < 0.0))
            {
                result.successful = false;
                result.reason = "Parameter '" + param.get_name() + "' values must be >= 0.";
                return false;
            }
            if (require_filter_range &&
                (vec[0] < 0.0 || vec[0] >= 1.0 || vec[1] < 0.0 || vec[1] >= 1.0))
            {
                result.successful = false;
                result.reason = "Parameter '" + param.get_name() + "' values must be in [0, 1).";
                return false;
            }
            return true;
        };

        auto validate_double = [&result](const rclcpp::Parameter &param,
                                         bool require_positive = false,
                                         bool require_nonnegative = false,
                                         bool require_nonzero = false) -> bool
        {
            if (param.get_type() != rclcpp::ParameterType::PARAMETER_DOUBLE)
            {
                result.successful = false;
                result.reason = "Parameter '" + param.get_name() + "' must be a double.";
                return false;
            }
            const double val = param.as_double();
            if (!std::isfinite(val))
            {
                result.successful = false;
                result.reason = "Parameter '" + param.get_name() + "' must be finite.";
                return false;
            }
            if (require_positive && val <= 0.0)
            {
                result.successful = false;
                result.reason = "Parameter '" + param.get_name() + "' must be > 0.";
                return false;
            }
            if (require_nonnegative && val < 0.0)
            {
                result.successful = false;
                result.reason = "Parameter '" + param.get_name() + "' must be >= 0.";
                return false;
            }
            if (require_nonzero && val == 0.0)
            {
                result.successful = false;
                result.reason = "Parameter '" + param.get_name() + "' must be != 0.";
                return false;
            }
            return true;
        };

        for (const auto &param : params)
        {
            const auto &name = param.get_name();
            if (name == "gains_attitude.kq" || name == "gains_attitude.ko")
            {
                if (!validate_vec3(param))
                {
                    return result;
                }
            }
            else if (name == "max_torque" || name == "inertia")
            {
                if (!validate_vec3(param, true))
                {
                    return result;
                }
            }
            else if (name == "nn.P_1" || name == "nn.P_2" || name == "nn.Q_1" ||
                     name == "nn.Q_2" || name == "nn.eta")
            {
                if (!validate_vec2(param, true))
                {
                    return result;
                }
            }
            else if (name == "nn.lambda_chi")
            {
                if (!validate_vec2(param, false, true))
                {
                    return result;
                }
            }
            else if (name == "nn.k_pd")
            {
                if (!validate_vec2(param))
                {
                    return result;
                }
            }
            else if (name == "nn.R_1" || name == "nn.R_2" || name == "nn.dt")
            {
                if (!validate_double(param, true))
                {
                    return result;
                }
            }
            else if (name == "nn.b_psi_1" || name == "nn.b_psi_2")
            {
                if (!validate_double(param, false, false, true))
                {
                    return result;
                }
            }
            else if (name == "T_u")
            {
                if (!validate_double(param, false, true))
                {
                    return result;
                }
            }
            else if (name == "inertia_psi_scale")
            {
                if (!validate_double(param))
                {
                    return result;
                }
            }
            else if (name == "nn.u_nn_s" || name == "nn.freeze_weights")
            {
                if (param.get_type() != rclcpp::ParameterType::PARAMETER_BOOL)
                {
                    result.successful = false;
                    result.reason = "Parameter '" + name + "' must be a bool.";
                    return result;
                }
            }
        }

        for (const auto &param : params)
        {
            if (param.get_name() == "gains_attitude.kq")
            {
                auto kq_param = param.as_double_array();

                K_q << -kq_param[0], 0, 0,
                    0, -kq_param[1], 0,
                    0, 0, -kq_param[2];

                RCLCPP_INFO(this->get_logger(), "kq = [%.2f, %.2f, %.2f]", K_q(0, 0), K_q(1, 1), K_q(2, 2));
            }
            else if (param.get_name() == "gains_attitude.ko")
            {
                auto ko_param = param.as_double_array();

                K_o << -ko_param[0], 0, 0,
                    0, -ko_param[1], 0,
                    0, 0, -ko_param[2];

                RCLCPP_INFO(this->get_logger(), "ko = [%.2f, %.2f, %.2f]", K_o(0, 0), K_o(1, 1), K_o(2, 2));
            }
            else if (param.get_name() == "max_torque")
            {
                auto max_torque_ = param.as_double_array();

                max_torque << max_torque_[0],
                    max_torque_[1],
                    max_torque_[2];

                RCLCPP_INFO(this->get_logger(), "max_torque = [%.2f, %.2f, %.2f]", max_torque(0), max_torque(1), max_torque(2));
            }
            else if (param.get_name() == "inertia")
            {
                set_inertia_matrix(param.as_double_array());

                RCLCPP_INFO(this->get_logger(), "inertia = [%.6f, %.6f, %.6f] (inertia_psi_scale = %.4f)",
                            J(0, 0), J(1, 1), J(2, 2), inertia_psi_scale);
            }
            else if (param.get_name() == "inertia_psi_scale")
            {
                inertia_psi_scale = clamp_inertia_psi_scale(param.as_double());
                apply_inertia_scaling();

                RCLCPP_INFO(this->get_logger(), "inertia_psi_scale = %.4f (J_zz = %.6f)",
                            inertia_psi_scale, J(2, 2));
            }
            else if (param.get_name() == "nn.u_nn_s")
            {
                u_nn_s = param.as_bool();
                RCLCPP_INFO(this->get_logger(), "nn.u_nn_s = %s", u_nn_s ? "true" : "false");
            }
            else if (param.get_name() == "nn.freeze_weights")
            {
                freeze_weights = param.as_bool();
                RCLCPP_INFO(this->get_logger(), "nn.freeze_weights = %s", freeze_weights ? "true" : "false");
            }
            else if (param.get_name() == "nn.P_1")
            {
                auto P_1_param = param.as_double_array();
                P_1_k << P_1_param[0], 0.0, 0.0, P_1_param[1];
                RCLCPP_INFO(this->get_logger(), "P_1k: [%.2f, %.2f]", P_1_k(0, 0), P_1_k(1, 1));
            }
            else if (param.get_name() == "nn.P_2")
            {
                auto P_2_param = param.as_double_array();
                P_2_k << P_2_param[0], 0.0, 0.0, P_2_param[1];
                RCLCPP_INFO(this->get_logger(), "P_2k: [%.2f, %.2f]", P_2_k(0, 0), P_2_k(1, 1));
            }
            else if (param.get_name() == "nn.Q_1")
            {
                auto Q_1_param = param.as_double_array();
                Q_1_k << Q_1_param[0], 0.0, 0.0, Q_1_param[1];
                RCLCPP_INFO(this->get_logger(), "Q_1k: [%.8f, %.8f]", Q_1_k(0, 0), Q_1_k(1, 1));
            }
            else if (param.get_name() == "nn.Q_2")
            {
                auto Q_2_param = param.as_double_array();
                Q_2_k << Q_2_param[0], 0.0, 0.0, Q_2_param[1];
                RCLCPP_INFO(this->get_logger(), "Q_2k: [%.8f, %.8f]", Q_2_k(0, 0), Q_2_k(1, 1));
            }
            else if (param.get_name() == "nn.eta")
            {
                auto eta_param = param.as_double_array();
                eta << eta_param[0], eta_param[1];
                RCLCPP_INFO(this->get_logger(), "eta: [%.4f, %.4f]", eta(0), eta(1));
            }
            else if (param.get_name() == "nn.lambda_chi")
            {
                auto lambda_chi_param = param.as_double_array();
                lambda_chi << lambda_chi_param[0], lambda_chi_param[1];
                RCLCPP_INFO(this->get_logger(), "lambda_chi: [%.4f, %.4f]", lambda_chi(0), lambda_chi(1));
            }
            else if (param.get_name() == "nn.k_pd")
            {
                auto k_pd_param = param.as_double_array();
                k_pd << k_pd_param[0], k_pd_param[1];
                RCLCPP_INFO(this->get_logger(), "k_pd: [%.2f, %.2f]", k_pd(0), k_pd(1));
            }
            else if (param.get_name() == "nn.R_1")
            {
                R_1_k = param.as_double();
                RCLCPP_INFO(this->get_logger(), "R_1 = %.8f", R_1_k);
            }
            else if (param.get_name() == "nn.R_2")
            {
                R_2_k = param.as_double();
                RCLCPP_INFO(this->get_logger(), "R_2 = %.8f", R_2_k);
            }
            else if (param.get_name() == "nn.b_psi_1")
            {
                b_psi_1 = param.as_double();
                RCLCPP_INFO(this->get_logger(), "b_psi_1 = %.4f", b_psi_1);
            }
            else if (param.get_name() == "nn.b_psi_2")
            {
                b_psi_2 = param.as_double();
                RCLCPP_INFO(this->get_logger(), "b_psi_2 = %.4f", b_psi_2);
            }
            else if (param.get_name() == "nn.dt")
            {
                dt_nn = param.as_double();
                RCLCPP_INFO(this->get_logger(), "nn.dt = %.4f", dt_nn);
            }
            else if (param.get_name() == "T_u")
            {
                T_u = param.as_double();
                RCLCPP_INFO(this->get_logger(), "T_u = %.4f", T_u);
            }
            else
            {
                RCLCPP_WARN(this->get_logger(), "Parameter %s not recognized.", param.get_name().c_str());
            }
        }

        return result;
    }

    void offboard_timer_callback()
    {
        if (DesiredDirection_recived)
        {
            publish_offboard_control_mode();

            if (offboard_setpoint_counter_ < 10)
            {
                offboard_setpoint_counter_++;
                return;
            }

            if (!offboard_requested_)
            {
                // PX4 custom mode: Offboard
                publish_vehicle_command(
                    VehicleCommand::VEHICLE_CMD_DO_SET_MODE,
                    1.0f,
                    6.0f);

                arm();

                offboard_requested_ = true;
            }
        }
    }

    // Funciones callback de suscripciones
    //    --------------------------    //
    void desired_direction_callback(const DesiredDirection &msg)
    {
        ud_hat = msg;
        DesiredDirection_recived = true;
    }

    void vehicle_odom_callback(const px4_msgs::msg::VehicleOdometry &msg)
    {
        if (!DesiredDirection_recived)
        {
            return;
        }
        // Lectura de la actitud y velocidad angular en el cuerpo

        q = Quaterniond(msg.q[0],
                        msg.q[1],
                        msg.q[2],
                        msg.q[3]);

        Omega << msg.angular_velocity[0],
            msg.angular_velocity[1],
            msg.angular_velocity[2];

        dt = static_cast<int64_t>(ud_hat.timestamp_sample) - static_cast<int64_t>(msg.timestamp_sample);

        if (abs(dt) > 20000L)
        {
            DesiredDirection_recived = false;
        }

        // Si no hay información aún del nodo de posición, no calcula actitud

        if (!DesiredDirection_recived)
        {
            return;
        }

        // Vector de dirección deseado y su derivada

        ud_h << ud_hat.u.x,
            ud_hat.u.y,
            ud_hat.u.z;

        ud_h_d << ud_hat.u_d.x,
            ud_hat.u_d.y,
            ud_hat.u_d.z;

        // RCLCPP_INFO(this->get_logger(), "ud_p: [%.4f, %.4f, %.4f] ud_norm: %.2f",ud_h[0], ud_h[1], ud_h[2], ud_h.norm());
        // RCLCPP_DEBUG(this->get_logger(), "||u_hat|quaternion_debug_| = %.6f, u_hat^T u_hat_dot = %.6e", ud_h.norm(), ud_h.dot(ud_h_d));

        // Evaluación de algunas funciones que se repiten

        psid = ud_hat.heading;
        psid_d = ud_hat.heading_rate;

        den = sqrt(-2.0f * ud_h[2] + 2);
        cp_ = cos(psid / 2.0f);
        sp_ = sin(psid / 2.0f);

        // Creación del cuaternión deseado -> q_d

        q_d = Quaterniond(0.5 * den * cp_,
                          (-ud_h[0] * sp_ + ud_h[1] * cp_) / den,
                          (-ud_h[0] * cp_ - ud_h[1] * sp_) / den,
                          0.5 * den * sp_);

        cp = cos(psid);
        sp = sin(psid);
        den_two = ud_h[2] - 1;

        // Creación del vector de velocidades angulares desedas -> Omega_d

        Omega_d << -sp * ud_h_d[0] + cp * ud_h_d[1] + ud_h_d[2] * (sp * ud_h[0] - cp * ud_h[1]) / den_two,
            -cp * ud_h_d[0] - sp * ud_h_d[1] + ud_h_d[2] * (cp * ud_h[0] + sp * ud_h[1]) / den_two,
            psid_d + (ud_h[0] * ud_h_d[1] - ud_h[1] * ud_h_d[0]) / den_two;

        // Normalización de cuaterniones -> q_d & q
        q_d.normalize();
        q.normalize();

        // Cálculo del error de actitud -> q_e

        q_e = q_d.conjugate() * q;
        q_e.normalize();

        // Función para evitar unwinding
        if (q_e.w() < 0.0f)
        {
            q_e.coeffs() *= -1.0f;
        }

        // Cálculo del error de velocidad angular -> Omega_e

        Omega_e = Omega - q_e.toRotationMatrix().transpose() * Omega_d;

        // Extracción de la parte vectorial de q_e
        q_e_v << q_e.x(),
            q_e.y(),
            q_e.z();

        // Pares deseados en el vehículo
        tau_control = J * (K_q * q_e_v + K_o * Omega_e) + Omega.cross(J * Omega);
        tau_pd_yaw = tau_control[2];

        // Extracción de yaw y velocidad angular en yaw para RHONN
        siny_cosp = 2.0 * (q.w() * q.z() + q.x() * q.y());
        cosy_cosp = 1.0 - 2.0 * (q.y() * q.y() + q.z() * q.z());
        yaw = std::atan2(siny_cosp, cosy_cosp);
        w_z = Omega(2);

        if (msg.timestamp_sample != 0 && msg.timestamp_sample > last_processed_sample_us_)
        {
            last_processed_sample_us_ = msg.timestamp_sample;
            timestamp_odom_ = msg.timestamp_sample;

            if (!yaw_state_initialized_)
            {
                yaw_prev_ = yaw;
                yaw_unwrapped_ = yaw;
                psid_prev_ = psid;
                psid_unwrapped_ = yaw_unwrapped_ + wrap_pi(psid - yaw_unwrapped_);
                chi_1_filtered = yaw_unwrapped_;
                chi_2_filtered = w_z;
                x_1_k = chi_1_filtered;
                x_2_k = chi_2_filtered;
                yaw_state_initialized_ = true;
            }
            else
            {
                yaw_unwrapped_ += wrap_pi(yaw - yaw_prev_);
                yaw_prev_ = yaw;
                psid_unwrapped_ += wrap_pi(psid - psid_prev_);
                psid_prev_ = psid;

                chi_1 = yaw_unwrapped_;
                chi_2 = w_z;

                // Filtros pasa bajas para posición angular en yaw y velocidad angular (sin filtrar señal de control)
                chi_1_filtered = lambda_chi(0) * chi_1_filtered + (1.0 - lambda_chi(0)) * chi_1;
                chi_2_filtered = lambda_chi(1) * chi_2_filtered + (1.0 - lambda_chi(1)) * chi_2;
            }

            chi_1 = yaw_unwrapped_;
            chi_2 = w_z;

            chi_1d_k = psid_unwrapped_;
            chi_2d_k = psid_d;
            chi_1d_kM1 = chi_1d_k + dt_nn * chi_2d_k;
            chi_1d_kM2 = chi_1d_k + 2.0 * dt_nn * chi_2d_k;

            rhonn_yaw_controller();
        }
        else
        {
            tau_nn_yaw = std::clamp(u_nn_s ? tau_nn_yaw : tau_pd_yaw, -max_torque[2], max_torque[2]);
        }

        tau_control[2] = tau_nn_yaw;

        // const uint64_t timestamp = this->get_clock()->now().nanoseconds() / 1000;

        // Creación del mensaje de thrust
        now_us = static_cast<uint64_t>(this->get_clock()->now().nanoseconds() / 1000);

        thrust.timestamp = now_us;
        tau.timestamp = now_us;

        thrust.timestamp_sample = msg.timestamp_sample;
        tau.timestamp_sample = msg.timestamp_sample;

        thrust.xyz[0] = 0;
        thrust.xyz[1] = 0;
        thrust.xyz[2] = ud_hat.t_d;

        // Normalización del torque

        tau_norm[0] = tau_control[0] / max_torque[0];
        tau_norm[1] = tau_control[1] / max_torque[1];
        tau_norm[2] = tau_control[2] / max_torque[2];

        tau_norm = tau_norm.cwiseMax(-1.0f).cwiseMin(1.0f);

        tau.xyz[0] = tau_norm[0];
        tau.xyz[1] = tau_norm[1];
        tau.xyz[2] = tau_norm[2];

        // Publicación del torque y thrust deseados

        QuaternionDebug q_deb;

        q_deb.q.w = q.w();
        q_deb.q.x = q.x();
        q_deb.q.y = q.y();
        q_deb.q.z = q.z();

        q_deb.q_d.w = q_d.w();
        q_deb.q_d.x = q_d.x();
        q_deb.q_d.y = q_d.y();
        q_deb.q_d.z = q_d.z();

        q_deb.q_e.w = q_e.w();
        q_deb.q_e.x = q_e.x();
        q_deb.q_e.y = q_e.y();
        q_deb.q_e.z = q_e.z();

        quaternion_debug_->publish(q_deb);
        tau_->publish(tau);
        thrust_->publish(thrust);
    }

    static double wrap_pi(double angle)
    {
        return std::atan2(std::sin(angle), std::cos(angle));
    }

    void rhonn_yaw_controller()
    {
        const auto control_start = SteadyClock::now();

        if (rx_count_ > 0)
        {
            dt_rx_real_ = std::chrono::duration<double>(control_start - last_rx_time_).count();
            dt_px4_rx_ = static_cast<double>(timestamp_odom_ - last_rx_sample_us_) * 1e-6;
        }
        last_rx_time_ = control_start;
        last_rx_sample_us_ = timestamp_odom_;
        ++rx_count_;

        const rclcpp::Time ros_now = this->get_clock()->now();

        // ---------------------------------------------------------------
        // Cálculo de las activaciones neuronales
        // ---------------------------------------------------------------
        S_chi_1 = std::tanh(0.01 * chi_1_filtered);
        S_chi_2 = std::tanh(0.1 * chi_2_filtered);

        // ---------------------------------------------------------------
        // Cálculo de los errores de predicción neuronal
        // ---------------------------------------------------------------
        eps_1_k = chi_1_filtered - x_1_k;
        eps_2_k = chi_2_filtered - x_2_k;

        // ---------------------------------------------------------------
        // Actualización de los pesos sinápticos (EKF, forma de Joseph)
        // ---------------------------------------------------------------
        if (!freeze_weights)
        {
            // 1. Jacobianos de medición
            H_1_k << S_chi_1, 1.0;
            H_2_k << S_chi_2, 1.0;

            // 2. Covarianza de innovación
            M_1_k = (H_1_k.transpose() * P_1_k * H_1_k)(0, 0) + R_1_k;
            M_2_k = (H_2_k.transpose() * P_2_k * H_2_k)(0, 0) + R_2_k;

            // 3. Ganancias de Kalman
            K_1_k = (P_1_k * H_1_k) / M_1_k;
            K_2_k = (P_2_k * H_2_k) / M_2_k;

            // 4. Ganancias efectivas de aprendizaje
            L1 = eta[0] * K_1_k;
            L2 = eta[1] * K_2_k;

            // 5. Actualización de pesos
            W_1_kM1 = W_1_k + L1 * eps_1_k;
            W_2_kM1 = W_2_k + L2 * eps_2_k;

            // 6. Actualización de covarianzas: forma de Joseph
            A1 = I - L1 * H_1_k.transpose();
            A2 = I - L2 * H_2_k.transpose();

            P_1_kM1 = A1 * P_1_k * A1.transpose() + L1 * R_1_k * L1.transpose() + Q_1_k;
            P_2_kM1 = A2 * P_2_k * A2.transpose() + L2 * R_2_k * L2.transpose() + Q_2_k;

            // 7. Corrección de simetría numérica
            P_1_kM1 = 0.5 * (P_1_kM1 + P_1_kM1.transpose()).eval();
            P_2_kM1 = 0.5 * (P_2_kM1 + P_2_kM1.transpose()).eval();

            // 8. Guardar estados actualizados
            W_1_k = W_1_kM1;
            W_2_k = W_2_kM1;

            P_1_k = P_1_kM1;
            P_2_k = P_2_kM1;
        }
        else
        {
            K_1_k.setZero();
            K_2_k.setZero();
        }

        // ---------------------------------------------------------------
        // Predicción de posición angular en yaw con activaciones actuales
        // ---------------------------------------------------------------
        x_1_kM1 = W_1_k[0] * S_chi_1 + W_1_k[1] + b_psi_1 * chi_2_filtered;

        // ---------------------------------------------------------------
        // Errores de seguimiento neuronal y ley de control (sin filtrar)
        // ---------------------------------------------------------------
        e_1_k = chi_1_filtered - chi_1d_k;
        e_2_k = (x_1_kM1 - chi_1d_kM1 - e_1_k) / dt_nn;

        D_k = -k_pd(0) * e_1_k - k_pd(1) * e_2_k;

        e_1_kM1 = e_1_k + dt_nn * e_2_k;
        e_2_kM1 = e_2_k + dt_nn * D_k;

        S_chi_1_kM1 = std::tanh(0.01 * x_1_kM1);

        f_psi_1_kM1 = W_1_k[0] * S_chi_1_kM1 + W_1_k[1];
        f_psi_2_k = W_2_k[0] * S_chi_2 + W_2_k[1];

        e_psi_1_kM2 = e_1_kM1 + dt_nn * e_2_kM1;

        delta_k = chi_1d_kM2 + e_psi_1_kM2 - f_psi_1_kM1;

        x_psi_2_d_kM1 = delta_k / b_psi_1;

        U_psi = (x_psi_2_d_kM1 - f_psi_2_k) / b_psi_2;

        const double coriolis_z = (Omega.cross(J * Omega))(2);
        u_neural_raw = J(2, 2) * U_psi + coriolis_z;

        if (u_nn_s)
        {
            sw_flag = true;
            if (sw_flag && !sw_flag_prev)
            {
                t_sw = ros_now;
            }

            if (T_u <= 0.0)
            {
                alpha = 1.0;
            }
            else
            {
                t_alpha = (ros_now - t_sw).seconds() / T_u;
                if (t_alpha <= 1.0)
                {
                    alpha = 6.0 * std::pow(t_alpha, 5) - 15.0 * std::pow(t_alpha, 4) + 10.0 * std::pow(t_alpha, 3);
                }
                else
                {
                    alpha = 1.0;
                }
            }
        }
        else
        {
            sw_flag = false;
            alpha = 0.0;
        }

        sw_flag_prev = sw_flag;

        u_requested = alpha * u_neural_raw + (1.0 - alpha) * tau_pd_yaw;
        tau_nn_yaw = std::clamp(u_requested, -max_torque[2], max_torque[2]);

        x_2_kM1 = f_psi_2_k + b_psi_2 * ((tau_nn_yaw - coriolis_z) / J(2, 2));

        control_execution_us_ = std::chrono::duration<double, std::micro>(SteadyClock::now() - control_start).count();
        nn_debug_function();

        x_1_k = x_1_kM1;
        x_2_k = x_2_kM1;
    }

    void nn_debug_function()
    {
        nn_debug_msg.timestamp = static_cast<uint64_t>(this->get_clock()->now().nanoseconds() / 1000);
        nn_debug_msg.timestamp_sample = timestamp_odom_;
        nn_debug_msg.w_1[0] = W_1_k[0];
        nn_debug_msg.w_1[1] = W_1_k[1];
        nn_debug_msg.w_2[0] = W_2_k[0];
        nn_debug_msg.w_2[1] = W_2_k[1];
        nn_debug_msg.chi[0] = chi_1_filtered;
        nn_debug_msg.chi[1] = chi_2_filtered;
        nn_debug_msg.eps[0] = eps_1_k;
        nn_debug_msg.eps[1] = eps_2_k;
        nn_debug_msg.error[0] = e_1_k;
        nn_debug_msg.error[1] = e_2_k;
        nn_debug_msg.x[0] = x_1_k;
        nn_debug_msg.x[1] = x_2_k;
        nn_debug_msg.u_nn = u_neural_raw;
        nn_debug_msg.u_norm = tau_pd_yaw;
        nn_debug_msg.dt_real = dt_rx_real_;
        nn_debug_msg.dt_rx_real = dt_rx_real_;
        nn_debug_msg.dt_px4_rx = dt_px4_rx_;
        nn_debug_msg.execution_us = control_execution_us_;
        nn_debug_msg.alpha_u = alpha;
        nn_debug_msg.u_cmd = u_requested;

        nn_yaw_debug_pub_->publish(nn_debug_msg);
    }

    rclcpp::Subscription<DesiredDirection>::SharedPtr desired_direction_;
    rclcpp::Subscription<VehicleOdometry>::SharedPtr vehicle_odometry_;

    rclcpp::Publisher<VehicleTorqueSetpoint>::SharedPtr tau_;
    rclcpp::Publisher<VehicleThrustSetpoint>::SharedPtr thrust_;
    rclcpp::Publisher<OffboardControlMode>::SharedPtr offboard_control_mode_publisher_;
    rclcpp::Publisher<VehicleCommand>::SharedPtr vehicle_command_publisher_;
    rclcpp::Publisher<QuaternionDebug>::SharedPtr quaternion_debug_;
    rclcpp::Publisher<NeuralNetworkDebugV2>::SharedPtr nn_yaw_debug_pub_;

    void arm();
    void publish_offboard_control_mode();
    void publish_vehicle_command(uint16_t command, float param1 = 0.0, float param2 = 0.0);
};

void AttitudeControl::arm()
{
    publish_vehicle_command(VehicleCommand::VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0);

    RCLCPP_INFO(this->get_logger(), "Arm command send");
}

void AttitudeControl::publish_offboard_control_mode()
{
    OffboardControlMode msg{};

    msg.position = false;
    msg.velocity = false;
    msg.acceleration = false;
    msg.attitude = false;
    msg.body_rate = false;
    msg.thrust_and_torque = true;
    msg.direct_actuator = false;

    msg.timestamp =
        this->get_clock()->now().nanoseconds() / 1000;

    offboard_control_mode_publisher_->publish(msg);
}

void AttitudeControl::publish_vehicle_command(uint16_t command, float param1, float param2)
{
    VehicleCommand msg{};
    msg.param1 = param1;
    msg.param2 = param2;
    msg.command = command;
    msg.target_system = 1;
    msg.target_component = 1;
    msg.source_system = 1;
    msg.source_component = 1;
    msg.from_external = true;
    msg.timestamp = this->get_clock()->now().nanoseconds() / 1000;
    vehicle_command_publisher_->publish(msg);
}

int main(int argc, char *argv[])
{
    std::cout << "Attitude control node..." << std::endl;
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<AttitudeControl>());
    rclcpp::shutdown();
    return 0;
}