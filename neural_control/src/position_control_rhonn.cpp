#include <memory>

#include <chrono>
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/string.hpp"
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <control_interfaces/msg/extended_trajectory_setpoint.hpp>
#include <px4_msgs/msg/vehicle_local_position.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <control_interfaces/msg/desired_direction.hpp>
#include <control_interfaces/msg/neural_network_debug_v2.hpp>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <cmath>

using namespace std::chrono_literals;
using namespace px4_msgs::msg;
using namespace Eigen;
using namespace std;
using namespace geometry_msgs::msg;
using namespace control_interfaces::msg;
using std::placeholders::_1;

class PositionControlRhonn : public rclcpp::Node
{
public:
  PositionControlRhonn()
      : Node("position_control_rhonn")
  {
    // ------------------------------------------------- //
    // Parámetros del sistema

    this->declare_parameter<std::vector<double>>("gains_position.kp", {0.0, 0.0, 0.0});
    this->declare_parameter<std::vector<double>>("gains_position.kv", {0.0, 0.0, 0.0});

    this->declare_parameter<std::vector<double>>("nn.P_1", {0.0, 0.0});
    this->declare_parameter<std::vector<double>>("nn.P_2", {0.0, 0.0});
    this->declare_parameter<std::vector<double>>("nn.Q_1", {0.0, 0.0});
    this->declare_parameter<std::vector<double>>("nn.Q_2", {0.0, 0.0});
    this->declare_parameter<std::vector<double>>("nn.eta", {0.6, 0.6});
    this->declare_parameter<double>("nn.k_1", 1.0);
    this->declare_parameter<double>("nn.k_2", 0.1);
    this->declare_parameter<double>("nn.R_1", 0.1);
    this->declare_parameter<double>("nn.R_2", 0.1);
    this->declare_parameter<double>("nn.b_z_1", 0.001);
    this->declare_parameter<double>("nn.b_z_2", 0.1);
    this->declare_parameter<double>("nn.dt", 0.005);
    this->declare_parameter<double>("mass", 2.0);
    this->declare_parameter<bool>("nn.u_nn_s", false);
    this->declare_parameter<bool>("nn.freeze_weights", false);
    this->declare_parameter<double>("max_thrust", 34.19);
    this->declare_parameter<double>("gravity", 9.81);
    this->declare_parameter<std::vector<double>>("nn.lambda_chi", {0.9, 0.9});
    this->declare_parameter<std::vector<double>>("nn.k_pd", {200.0, 150.0});
    this->declare_parameter<double>("nn.lambda_U", 0.65);
    this->declare_parameter<double>("T_u", 1.0);
    this->declare_parameter<double>("mass_scale", 1.0);

    auto kp_param = this->get_parameter("gains_position.kp").as_double_array();
    auto kv_param = this->get_parameter("gains_position.kv").as_double_array();
    auto P_1_param = this->get_parameter("nn.P_1").as_double_array();
    auto P_2_param = this->get_parameter("nn.P_2").as_double_array();
    auto Q_1_param = this->get_parameter("nn.Q_1").as_double_array();
    auto Q_2_param = this->get_parameter("nn.Q_2").as_double_array();
    auto k_1_param = this->get_parameter("nn.k_1").as_double();
    auto k_2_param = this->get_parameter("nn.k_2").as_double();
    auto R_1_param = this->get_parameter("nn.R_1").as_double();
    auto R_2_param = this->get_parameter("nn.R_2").as_double();
    auto w_13_s_param = this->get_parameter("nn.b_z_1").as_double();
    auto w_23_s_param = this->get_parameter("nn.b_z_2").as_double();
    auto u_nn_s_param = this->get_parameter("nn.u_nn_s").as_bool();
    auto dt_param = this->get_parameter("nn.dt").as_double();
    auto eta_param = this->get_parameter("nn.eta").as_double_array();
    auto mass = this->get_parameter("mass").as_double();
    g = this->get_parameter("gravity").as_double();
    max_thrust_ = this->get_parameter("max_thrust").as_double();
    freeze_weights = this->get_parameter("nn.freeze_weights").as_bool();
    auto lambda_chi_param = this->get_parameter("nn.lambda_chi").as_double_array();
    auto k_pd_param = this->get_parameter("nn.k_pd").as_double_array();
    lambda_U = this->get_parameter("nn.lambda_U").as_double();
    T_u = this->get_parameter("T_u").as_double();

    u_nn_s = u_nn_s_param;
    eta << eta_param[0], eta_param[1];
    m_nom = mass;
    m_nom_save = m_nom;
    mass_scale = this->get_parameter("mass_scale").as_double();
    mge_z << 0, 0, g * m_nom;
    dt = dt_param;

    k_pd << k_pd_param[0], k_pd_param[1];

    lambda_chi << lambda_chi_param[0], lambda_chi_param[1];

    P_1_k << P_1_param[0], 0, 0, P_1_param[1];

    P_2_k << P_2_param[0], 0, 0, P_2_param[1];

    P_1_kM1 = P_1_k;

    P_2_kM1 = P_2_k;

    Q_1_k << Q_1_param[0], 0, 0, Q_1_param[1];

    Q_2_k << Q_2_param[0], 0, 0, Q_2_param[1];

    W_1_kM1 << 100.090027, -0.001800324;
    W_1_k = W_1_kM1;

    W_2_kM1 << 10.0, 0.0;
    W_2_k = W_2_kM1;

    k_1 = k_1_param;
    k_2 = k_2_param;

    R_1_k = R_1_param;
    R_2_k = R_2_param;

    b_z_1 = w_13_s_param;
    b_z_2 = w_23_s_param;

    K_p << -kp_param[0], 0, 0,
        0, -kp_param[1], 0,
        0, 0, -kp_param[2];

    K_v << -kv_param[0], 0, 0,
        0, -kv_param[1], 0,
        0, 0, -kv_param[2];

    RCLCPP_INFO(this->get_logger(), "Kp: [%.2f, %.2f, %.2f]", K_p(0, 0), K_p(1, 1), K_p(2, 2));
    RCLCPP_INFO(this->get_logger(), "Kv: [%.2f, %.2f, %.2f]", K_v(0, 0), K_v(1, 1), K_v(2, 2));
    RCLCPP_INFO(this->get_logger(), "P_1k: [%.2f, %.2f]", P_1_k(0, 0), P_1_k(1, 1));
    RCLCPP_INFO(this->get_logger(), "P_2k: [%.2f, %.2f]", P_2_k(0, 0), P_2_k(1, 1));
    RCLCPP_INFO(this->get_logger(), "Q_1k: [%.8f, %.8f]", Q_1_k(0, 0), Q_1_k(1, 1));
    RCLCPP_INFO(this->get_logger(), "Q_2k: [%.8f, %.8f]", Q_2_k(0, 0), Q_2_k(1, 1));
    RCLCPP_INFO(this->get_logger(), "k_1: %.2f k_2: %.2f", k_1, k_2);
    RCLCPP_INFO(this->get_logger(), "R_1: %.2f R_2: %.2f", R_1_k, R_2_k);
    RCLCPP_INFO(this->get_logger(), "b_z_1: %.4f b_z_2: %.4f", b_z_1, b_z_2);

    // ************************************************* //
    // ************************************************* //
    // Definición de los grupos de callbacks y sus opciones
    /*state_group_ = this->create_callback_group(
        rclcpp::CallbackGroupType::MutuallyExclusive);

    control_group_ = this->create_callback_group(
        rclcpp::CallbackGroupType::MutuallyExclusive);

    rhonn_nn_group_ = this->create_callback_group(
        rclcpp::CallbackGroupType::MutuallyExclusive);
  */
    rclcpp::SubscriptionOptions px4_options;
    rclcpp::SubscriptionOptions traj_options;

    // px4_options.callback_group = state_group_;
    // traj_options.callback_group = control_group_;

    // ************************************************* //
    // QoS settings

    auto px4_qos = rclcpp::QoS(rclcpp::QoSInitialization(RMW_QOS_POLICY_HISTORY_KEEP_LAST, 1));
    px4_qos.best_effort();
    px4_qos.transient_local();

    // ************************************************* //
    // Publishers

    ud_ = this->create_publisher<DesiredDirection>("desired_direction", 10);
    nn_debug_pub_ = this->create_publisher<NeuralNetworkDebugV2>("nn_debug", 10);

    // ************************************************* //
    // Subscriptions

    vehicle_local_pos_ =
        this->create_subscription<VehicleLocalPosition>(
            "fmu/out/vehicle_local_position_v1",
            px4_qos,
            std::bind(&PositionControlRhonn::vehicle_local_position_callback, this, _1),
            px4_options);

    desired_trajectory_ =
        this->create_subscription<ExtendedTrajectorySetpoint>(
            "desired_position",
            1,
            std::bind(&PositionControlRhonn::trajectory_callback, this, _1));

    // ************************************************* //
    // Callback para parámetros dinámicos

    param_callback_handle_ = this->add_on_set_parameters_callback(std::bind(&PositionControlRhonn::parameters_callback, this, std::placeholders::_1));

    // nn_update_timer = this->create_wall_timer(1ms,std::bind(&PositionControlRhonn::nn_update_callback,this));
  }

private:
  // rclcpp::TimerBase::SharedPtr nn_update_timer;

  rclcpp::Subscription<VehicleLocalPosition>::SharedPtr vehicle_local_pos_;
  rclcpp::Subscription<ExtendedTrajectorySetpoint>::SharedPtr desired_trajectory_;
  rclcpp::Publisher<DesiredDirection>::SharedPtr ud_;
  rclcpp::Publisher<NeuralNetworkDebugV2>::SharedPtr nn_debug_pub_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_callback_handle_;
  rclcpp::TimerBase::SharedPtr rhonn_timer_;

  // rclcpp::CallbackGroup::SharedPtr state_group_;
  // rclcpp::CallbackGroup::SharedPtr control_group_;
  // rclcpp::CallbackGroup::SharedPtr rhonn_nn_group_;

  using SteadyClock = std::chrono::steady_clock;

  SteadyClock::time_point last_control_start_{};

  bool control_clock_initialized_{false};

  double dt_control_real_{0.0};
  double control_execution_us_{0.0};

  // ************************************************* //
  // Actualización de parámetros dinámicos
  rcl_interfaces::msg::SetParametersResult parameters_callback(const std::vector<rclcpp::Parameter> &params)
  {
    rcl_interfaces::msg::SetParametersResult result;
    result.successful = true;

    for (const auto &param : params)
    {
      if (param.get_name() == "nn.freeze_weights")
      {
        freeze_weights = param.as_bool();

        RCLCPP_INFO(this->get_logger(), "freeze_weights = %s", freeze_weights ? "true" : "false");
      }

      else if (param.get_name() == "nn.u_nn_s")
      {
        u_nn_s = param.as_bool();

        RCLCPP_INFO(this->get_logger(), "u_nn_s = %s", u_nn_s ? "true" : "false");
      }

      else if (param.get_name() == "nn.P_1")
      {
        auto P_1_param = param.as_double_array();
        P_1_k << P_1_param[0], 0, 0, P_1_param[1];

        RCLCPP_INFO(this->get_logger(), "P_1k: [%.2f, %.2f]", P_1_k(0, 0), P_1_k(1, 1));
      }

      else if (param.get_name() == "nn.P_2")
      {
        auto P_2_param = param.as_double_array();
        P_2_k << P_2_param[0], 0, 0, P_2_param[1];

        RCLCPP_INFO(this->get_logger(), "P_2k: [%.2f, %.2f]", P_2_k(0, 0), P_2_k(1, 1));
      }

      else if (param.get_name() == "nn.Q_1")
      {
        auto Q_1_param = param.as_double_array();
        Q_1_k << Q_1_param[0], 0, 0, Q_1_param[1];

        RCLCPP_INFO(this->get_logger(), "Q_1k: [%.8f, %.8f]", Q_1_k(0, 0), Q_1_k(1, 1));
      }

      else if (param.get_name() == "nn.Q_2")
      {
        auto Q_2_param = param.as_double_array();
        Q_2_k << Q_2_param[0], 0, 0, Q_2_param[1];

        RCLCPP_INFO(this->get_logger(), "Q_2k: [%.8f, %.8f]", Q_2_k(0, 0), Q_2_k(1, 1));
      }

      else if (param.get_name() == "nn.eta")
      {
        auto eta_param = param.as_double_array();
        eta << eta_param[0], eta_param[1];

        RCLCPP_INFO(this->get_logger(), "eta: [%.4f, %.4f]", eta(0), eta(1));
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

        RCLCPP_INFO(this->get_logger(), "R_1 = %.2f", R_1_k);
      }

      else if (param.get_name() == "nn.R_2")
      {
        R_2_k = param.as_double();

        RCLCPP_INFO(this->get_logger(), "R_2 = %.2f", R_2_k);
      }
      else if (param.get_name() == "nn.b_z_1")
      {
        b_z_1 = param.as_double();

        RCLCPP_INFO(this->get_logger(), "b_z_1 = %.4f", b_z_1);
      }

      else if (param.get_name() == "nn.b_z_2")
      {
        b_z_2 = param.as_double();

        RCLCPP_INFO(this->get_logger(), "b_z_2 = %.4f", b_z_2);
      }

      else if (param.get_name() == "nn.dt")
      {
        dt = param.as_double();

        RCLCPP_INFO(this->get_logger(), "dt = %.4f", dt);
      }
      else if (param.get_name() == "mass")
      {
        m_nom = param.as_double();
        mge_z << 0, 0, g * m_nom;

        RCLCPP_INFO(this->get_logger(), "mass = %.2f", m_nom);
      }
      else if (param.get_name() == "max_thrust")
      {
        max_thrust_ = param.as_double();

        RCLCPP_INFO(this->get_logger(), "max_thrust = %.2f", max_thrust_);
      }
      else if (param.get_name() == "gains_position.kp")
      {
        auto kp_param = param.as_double_array();
        K_p << -kp_param[0], 0, 0,
            0, -kp_param[1], 0,
            0, 0, -kp_param[2];

        RCLCPP_INFO(this->get_logger(), "Kp: [%.2f, %.2f, %.2f]", K_p(0, 0), K_p(1, 1), K_p(2, 2));
      }
      else if (param.get_name() == "gravity")
      {
        g = param.as_double();
        mge_z << 0, 0, g * m_nom;

        RCLCPP_INFO(this->get_logger(), "gravity = %.2f", g);
      }
      else if (param.get_name() == "gains_position.kv")
      {
        auto kv_param = param.as_double_array();
        K_v << -kv_param[0], 0, 0,
            0, -kv_param[1], 0,
            0, 0, -kv_param[2];

        RCLCPP_INFO(this->get_logger(), "Kv: [%.2f, %.2f, %.2f]", K_v(0, 0), K_v(1, 1), K_v(2, 2));
      }
      else if (param.get_name() == "nn.lambda_chi")
      {
        auto lambda_chi_param = param.as_double_array();
        lambda_chi << lambda_chi_param[0], lambda_chi_param[1];

        RCLCPP_INFO(this->get_logger(), "lambda_chi_1 = %.4f, lambda_chi_2 = %.4f", lambda_chi_param[0], lambda_chi_param[1]);
      }
      else if (param.get_name() == "T_u")
      {
        T_u = param.as_double();
        RCLCPP_INFO(this->get_logger(), "T_u = %.4f", T_u);
      }
      else if (param.get_name() == "mass_scale")
      {
        mass_scale = param.as_double();

        if (mass_scale < 0.5)
        {
          RCLCPP_WARN(this->get_logger(), "mass_scale is too low, setting to 0.5");
          mass_scale = 0.5;
        }
        else if (mass_scale > 1.5)
        {
          RCLCPP_WARN(this->get_logger(), "mass_scale is too high, setting to 1.5");
          mass_scale = 1.5;
        }
        m_nom = mass_scale * m_nom_save;
        mge_z << 0, 0, g * m_nom;
        RCLCPP_INFO(this->get_logger(), "mass_scale = %.4f", mass_scale);
      }
      else
      {
        RCLCPP_WARN(this->get_logger(), "Parameter %s not recognized.", param.get_name().c_str());
      }
    }

    return result;
  }

  ExtendedTrajectorySetpoint reference_raw_{};
  DesiredDirection u_;

  Vector3d position_d{0.0, 0.0, -10.0};
  Vector3d position_{Vector3d::Zero()};
  Vector3d velocity_d{Vector3d::Zero()};
  Vector3d velocity_{Vector3d::Zero()};
  Vector3d acceleration_d{Vector3d::Zero()};
  Vector3d acceleration_{Vector3d::Zero()};
  Vector3d jerk_d{Vector3d::Zero()};
  Vector3d e_p{Vector3d::Zero()}, e_v{Vector3d::Zero()}, e_a{Vector3d::Zero()};
  Vector3d up{Vector3d::Zero()}, ud{Vector3d::Zero()}, up_d{Vector3d::Zero()}, ud_d{Vector3d::Zero()};

  Vector2d H_1_k{Vector2d::Zero()}, H_2_k{Vector2d::Zero()}, K_1_k{Vector2d::Zero()}, K_2_k{Vector2d::Zero()};
  Vector2d W_1_k{Vector2d::Zero()}, W_2_k{Vector2d::Zero()}, W_1_kM1{Vector2d::Zero()}, W_2_kM1{Vector2d::Zero()};
  Matrix3d K_p, K_v;
  Matrix2d P_1_km1{Matrix2d::Zero()}, P_2_km1{Matrix2d::Zero()}, P_1_k{Matrix2d::Zero()}, P_2_k{Matrix2d::Zero()}, Q_1_k{Matrix2d::Zero()}, Q_2_k{Matrix2d::Zero()};
  Matrix2d P_1_kM1{Matrix2d::Zero()}, P_2_kM1{Matrix2d::Zero()};
  Vector3d last_ud_hat{0.0f, 0.0f, -1.0f};
  Vector3d ud_hat{Vector3d::Zero()}, ud_hat_d{Vector3d::Zero()};
  Vector3d mge_z;
  Vector2d eta{Vector2d::Zero()};
  uint64_t timestamp_trajectory{0};
  uint64_t timestamp_local_position{0};
  uint64_t last_processed_sample_us{0};
  int64_t diff_t{0};

  rclcpp::Time last_ros_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time ros_time_{0, 0, RCL_ROS_TIME};
  double dt_ros_{0.0};
  double t_alpha{0.0};
  double T_u{1.0};
  double alpha{0.0};
  rclcpp::Time t_sw{0, 0, RCL_ROS_TIME};
  rclcpp::Time ros_now_{0, 0, RCL_ROS_TIME};
  bool u_nn_s{false};

  const uint64_t timestamp{static_cast<uint64_t>(this->get_clock()->now().nanoseconds() / 1000)};
  uint64_t nn_time_now{0};
  uint64_t nn_time_diff{0};
  uint64_t nn_time_last{0};
  double dt_px4_{0.0};
  double M_1_k{0.0}, M_2_k{0.0}, R_1_k{0.0}, R_2_k{0.0}, eps_1_k{0.0}, eps_2_k{0.0};
  double x_1_k{0.0}, x_2_k{0.0}, x_1_kM1{0.0}, x_2_kM1{0.0}, u_k{0.0};
  double chi_1{0.0}, chi_2{0.0}, S_chi_1{0.0}, S_chi_2{0.0}, S_chi_1_kM1{0.0};
  double chi_1_filtered{0.0}, chi_2_filtered{0.0};
  double chi_1d_k{0.0}, chi_1d_kM1{0.0}, chi_1d_kM2{0.0}, chi_2d_kM1{0.0};
  double e_2_k{0.0}, e_1_k{0.0}, e_1_kM1{0.0}, D_k{};
  double eps{0.0}, ud_norm{0.0}, last_ud_norm{0.0}, e_2_k_num{0.0};
  double vx1_hat{0.0}, vz_d_fd{0.0}, vz_d_msg{0.0}, u_neural_raw{0.0}, u_cmd{0.0};
  double S_chi_1_prev_{0.0};
  double S_chi_2_prev_{0.0};
  double max_thrust_{34.19};
  double f_z_1_kM1{0.0};
  double f_z_2_k{0.0};
  double e_z_1_kM2{0.0};
  double chi_2d_k{0.0};
  double x_z_2_d_kM1{0.0};
  double e_2_kM1{0.0};
  double x_z_1_d_kM2{0.0};
  double delta_k{0.0};
  double U_z{0.0};
  double u_requested{0.0};
  double msg_sample_time{0.0};
  double mass_scale{1.0};
  double U_z_filtered{0.0};
  double m_nom_save{0.0};
  float thrust_norm{0.0};
  Vector2d lambda_chi{Vector2d::Zero()};
  Vector2d k_pd{Vector2d::Zero()};

  bool nn_prediction_available_{false};
  bool freeze_weights{false};

  SteadyClock::time_point last_rx_time_{};

  uint64_t last_rx_sample_us_{0};
  uint64_t rx_count_{0};
  uint64_t repeated_control_count_{0};

  double dt_rx_real_{0.0};
  double dt_px4_rx_{0.0};

  double g = 9.81, m_nom{0.0}, b_z_1{0.0}, b_z_2{0.0};
  double k_1{0.0}, k_2{0.0}, dt{0.0};
  double lambda_U{0.0};

  bool vehicle_local_position_callback_flag = false;
  bool trajectory_callback_flag = false;
  bool rhonn_started_ = false;
  bool sw_flag = false;
  bool sw_flag_prev = false;
  bool sw_start = true;

  int64_t state_us{0};
  int64_t reference_us{0};

  Vector2d L1{Vector2d::Zero()};
  Vector2d L2{Vector2d::Zero()};

  Matrix2d A1{Matrix2d::Zero()};
  Matrix2d A2{Matrix2d::Zero()};
  const Matrix2d I{Matrix2d::Identity()};

  // Covarianzas después de corregir los pesos.
  Matrix2d P1_post{Matrix2d::Zero()};

  Matrix2d P2_post{Matrix2d::Zero()};

  NeuralNetworkDebugV2 nn_debug_msg;

  int nn_cycles_after_gap_ = 0;

  void tryStartRHONN()
  {
    if (rhonn_started_)
      return;

    if (!vehicle_local_position_callback_flag ||
        !trajectory_callback_flag)
      return;

    rhonn_started_ = true;

    RCLCPP_INFO(
        this->get_logger(),
        "RHONN iniciada: sincronizada con PX4");
  }
  void trajectory_callback(const ExtendedTrajectorySetpoint &msg)
  {
    reference_raw_ = msg;
    timestamp_trajectory = msg.timestamp;
    trajectory_callback_flag = true;

    position_d << msg.position[0], msg.position[1], msg.position[2];
    velocity_d << msg.velocity[0], msg.velocity[1], msg.velocity[2];
    acceleration_d << msg.acceleration[0], msg.acceleration[1], msg.acceleration[2];
    jerk_d << msg.jerk[0], msg.jerk[1], msg.jerk[2];

    chi_1d_k = -position_d[2];
    chi_2d_k = -velocity_d[2];
    chi_1d_kM1 = -msg.position_f[0];
    x_z_1_d_kM2 = -msg.position_f[1];

    tryStartRHONN();
  }

  void vehicle_local_position_callback(const VehicleLocalPosition &msg)
  {

    if (!trajectory_callback_flag)
    {
      return;
    }

    if (msg.timestamp_sample == 0 || msg.timestamp_sample <= last_processed_sample_us)
    {
      return;
    }

    last_processed_sample_us = msg.timestamp_sample;

    vehicle_local_position_callback_flag = true;

    chi_1 = -msg.z;
    chi_2 = -msg.vz;

    chi_1_filtered = lambda_chi(0) * chi_1_filtered + (1.0 - lambda_chi(0)) * chi_1;
    chi_2_filtered = lambda_chi(1) * chi_2_filtered + (1.0 - lambda_chi(1)) * chi_2;
    // ***************************************************** //
    // Reconstrucción del estado del vehículo a partir de la información de PX4
    position_ << msg.x, msg.y, msg.z;
    velocity_ << msg.vx, msg.vy, msg.vz;
    acceleration_ << msg.ax, msg.ay, msg.az;

    timestamp_local_position = msg.timestamp_sample;

    // Convertir antes de restar para conservar el signo.
    state_us = static_cast<int64_t>(msg.timestamp_sample);

    reference_us = static_cast<int64_t>(timestamp_trajectory);

    // Desfase entre la muestra de estado y la referencia recibida.
    diff_t = state_us - reference_us;
    msg_sample_time = msg.timestamp_sample;

    const auto rx_now = SteadyClock::now();

    if (rx_count_ > 0)
    {
      dt_rx_real_ = std::chrono::duration<double>(rx_now - last_rx_time_).count();

      dt_px4_rx_ = static_cast<double>(msg.timestamp_sample - last_rx_sample_us_) * 1e-6;
    }

    last_rx_time_ = rx_now;
    last_rx_sample_us_ = msg.timestamp_sample;

    ++rx_count_;
    tryStartRHONN();

    if (rhonn_started_)
    {
      rhonn_nn_control_update();
    }
    // ------------------------------------------------------------------
  }

  void desired_force_direction_and_thrust()
  {
    // Cálculo de los errores de posición, velocidad y aceleración

    e_p = position_ - position_d;
    e_v = velocity_ - velocity_d;
    e_a = acceleration_ - acceleration_d;

    // Creación de la señal virtual de control y su derivada -> ud y ud_p

    up = K_p * e_p + K_v * e_v;

    ud = up - mge_z + m_nom * acceleration_d;

    // Derivada de ud

    up_d = K_p * e_v + K_v * e_a;

    ud_d = up_d + m_nom * jerk_d;

    double u_min = -0.1 * m_nom * g;

    if (ud[2] > u_min)
    {
      ud[2] = u_min;
      ud_d[2] = 0.0;
    }

    // epsilon para evitar la división por cero en el cálculo de ud_hat
    eps = 0.05 * m_nom * g;
    // Norma de la señal virtual de control
    ud_norm = ud.norm();

    if (ud_norm < eps)
    {

      ud_hat = last_ud_hat;
      ud_hat_d.setZero();
    }
    else
    {
      // Vector de dirección ud normalizado
      ud_hat = ud / ud_norm;

      // Derivada del vector ud normalizado

      ud_hat_d = ud_d / ud_norm - (ud * (ud.dot(ud_d)) / pow(ud_norm, 3));
      last_ud_hat = ud_hat;
    }

    // RCLCPP_INFO(this->get_logger(), "ud_p: [%.4f, %.4f, %.4f] ud_norm: %.2f",ud_hat(0), ud_hat(1), ud_hat(2), ud_hat.norm());

    const uint64_t now_us = static_cast<uint64_t>(this->get_clock()->now().nanoseconds() / 1000);

    u_.timestamp = now_us;
    u_.timestamp_sample = msg_sample_time;

    u_.u.x = ud_hat[0];
    u_.u.y = ud_hat[1];
    u_.u.z = ud_hat[2];

    u_.u_d.x = ud_hat_d[0];
    u_.u_d.y = ud_hat_d[1];
    u_.u_d.z = ud_hat_d[2];
  }

  void rhonn_nn_control_update()
  {

    if (!trajectory_callback_flag || !vehicle_local_position_callback_flag)
    {
      return;
    }

    const auto control_start = SteadyClock::now();

    if (control_clock_initialized_)
    {
      dt_control_real_ = std::chrono::duration<double>(control_start - last_control_start_).count();
    }
    else
    {
      dt_control_real_ = dt;
      control_clock_initialized_ = true;
    }

    last_control_start_ = control_start;

    nn_time_now = timestamp_local_position;
    ros_now_ = this->get_clock()->now();

    if (nn_time_last != 0 && nn_time_now > nn_time_last)
    {
      nn_time_diff = nn_time_now - nn_time_last;
    }
    else
    {
      nn_time_diff = 0;
    }

    dt_px4_ = static_cast<double>(nn_time_diff) * 1e-6;
    nn_time_last = nn_time_now;
    dt_ros_ = (ros_now_ - last_ros_time_).seconds();
    last_ros_time_ = ros_now_;

    desired_force_direction_and_thrust();

    // ---------------------------------------------------------------
    // Cálculo de las activaciones neuronales
    // ---------------------------------------------------------------
    S_chi_1 = tanh(0.01 * chi_1_filtered);
    S_chi_2 = tanh(0.1 * chi_2_filtered);

    // ---------------------------------------------------------------
    // Cálculo de los errores de predicción neuronal
    // ---------------------------------------------------------------

    eps_1_k = chi_1_filtered - x_1_k;
    eps_2_k = chi_2_filtered - x_2_k;

    // ---------------------------------------------------------------
    // Actualización de los pesos sinápticos
    // ---------------------------------------------------------------
    /*
    H_1_k << S_chi_1, 1.0;
    H_2_k << S_chi_2, 1.0;

    M_1_k = H_1_k.transpose() * P_1_k * H_1_k + R_1_k;
    M_2_k = H_2_k.transpose() * P_2_k * H_2_k + R_2_k;

    K_1_k = (P_1_k * H_1_k) / M_1_k;
    K_2_k = (P_2_k * H_2_k) / M_2_k;

    // Ganancias realmente aplicadas a los pesos.
    L1 = eta[0] * K_1_k;
    L2 = eta[1] * K_2_k;

    W_1_kM1 = W_1_k + L1 * eps_1_k;
    W_2_kM1 = W_2_k + L2 * eps_2_k;

    P_1_kM1 = P_1_k - K_1_k * H_1_k.transpose() * P_1_k + Q_1_k;
    P_2_kM1 = P_2_k - K_2_k * H_2_k.transpose() * P_2_k + Q_2_k;

    P_1_k = P_1_kM1;
    P_2_k = P_2_kM1;

    */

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

      Matrix2d A1 = I - L1 * H_1_k.transpose();
      Matrix2d A2 = I - L2 * H_2_k.transpose();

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
      W_1_kM1 = W_1_k;
      W_2_kM1 = W_2_k;
    }

    // ---------------------------------------------------------------
    // Predicción de posición con las activaciones actuales.
    // ---------------------------------------------------------------

    x_1_kM1 = W_1_k[0] * S_chi_1 + W_1_k[1] + b_z_1 * chi_2_filtered;

    // ---------------------------------------------------------------
    //  Errores de seguimiento neuronal

    e_1_k = chi_1_filtered - chi_1d_k;

    e_2_k = (x_1_kM1 - chi_1d_kM1 - e_1_k) / dt;

    D_k = -k_pd(0) * e_1_k - k_pd(1) * e_2_k;

    e_1_kM1 = e_1_k + dt * e_2_k;

    e_2_kM1 = e_2_k + dt * D_k;

    S_chi_1_kM1 = tanh(0.01 * (x_1_kM1));

    f_z_1_kM1 = W_1_k[0] * S_chi_1_kM1 + W_1_k[1];

    f_z_2_k = W_2_k[0] * S_chi_2 + W_2_k[1];

    e_z_1_kM2 = e_1_kM1 + dt * e_2_kM1;

    // ---------------------------------------------------------------
    // Velocidad virtual deseada y empuje neuronal.
    // ---------------------------------------------------------------
    delta_k = x_z_1_d_kM2 + e_z_1_kM2 - f_z_1_kM1;

    x_z_2_d_kM1 = 1.0 / b_z_1 * delta_k;

    U_z = 1.0 / b_z_2 * (x_z_2_d_kM1 - f_z_2_k);

    U_z_filtered = lambda_U * U_z_filtered + (1.0 - lambda_U) * U_z;

    u_neural_raw = (m_nom) * (U_z_filtered + g);

    // u_requested = u_nn_s ? u_neural_raw : ud_norm;

    if (u_nn_s)
    {

      sw_flag = true;

      if (sw_flag && !sw_flag_prev)
      {
        t_sw = ros_now_;
      }

      t_alpha = (ros_now_ - t_sw).seconds() / T_u;

      if (t_alpha <= 1.0)
      {
        alpha = 6 * pow(t_alpha, 5) - 15 * pow(t_alpha, 4) + 10 * pow(t_alpha, 3);
      }
      else
      {
        alpha = 1.0;
      }
    }
    else
    {
      sw_flag = false;
      alpha = 0.0;
    }

    sw_flag_prev = sw_flag;

    u_requested = alpha * u_neural_raw + (1 - alpha) * ud_norm;

    // Limitar tanto el comando neuronal como el PD.
    u_cmd = std::clamp(u_requested, 0.0, max_thrust_);

    x_2_kM1 = f_z_2_k + b_z_2 * (-g + u_cmd / m_nom);

    nn_debug_function();

    x_1_k = x_1_kM1;
    x_2_k = x_2_kM1;

    S_chi_1_prev_ = S_chi_1;
    S_chi_2_prev_ = S_chi_2;

    nn_prediction_available_ = true;

    // Normalización del thrust
    thrust_norm = u_cmd / max_thrust_;
    thrust_norm = std::clamp(thrust_norm, 0.0f, 1.0f);

    u_.t_d = -thrust_norm; // negativo porque el thrust es hacia abajo en NED
    u_.heading = reference_raw_.heading;
    u_.heading_rate = reference_raw_.heading_rate;

    ud_->publish(u_);

    control_execution_us_ = std::chrono::duration<double, std::micro>(SteadyClock::now() - control_start).count();
  }

  void nn_debug_function()
  {

    nn_debug_msg.timestamp = static_cast<uint64_t>(this->get_clock()->now().nanoseconds() / 1000);
    nn_debug_msg.timestamp_sample = timestamp_local_position;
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
    nn_debug_msg.u_norm = ud_norm;
    nn_debug_msg.dt_rx_real = dt_rx_real_;
    nn_debug_msg.dt_px4_rx = dt_px4_rx_;
    nn_debug_msg.execution_us = control_execution_us_;
    nn_debug_msg.alpha_u = alpha;
    nn_debug_msg.u_cmd = u_requested;

    nn_debug_pub_->publish(nn_debug_msg);
  }
};

int main(int argc, char *argv[])
{
  std::cout
      << "Position RHONN based control node..."
      << std::endl;

  rclcpp::init(argc, argv);

  auto node = std::make_shared<PositionControlRhonn>();

  rclcpp::executors::SingleThreadedExecutor executor;

  executor.add_node(node);
  executor.spin();

  executor.remove_node(node);

  rclcpp::shutdown();

  return 0;
}
