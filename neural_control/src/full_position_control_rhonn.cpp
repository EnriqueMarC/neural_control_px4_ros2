#include <memory>

#include <chrono>
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/string.hpp"
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <control_interfaces/msg/extended_trajectory_setpoint_v2.hpp>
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

class EKF_RHONN
{
  using Matrix4x2d = Eigen::Matrix<double, 4, 2>;

public:
  Matrix4d P = Matrix4d::Zero();
  Matrix4d Q = Matrix4d::Zero();
  Matrix2d R = Matrix2d::Zero();
  Vector4d W = Vector4d::Zero();
  Vector2d estimation_error = Vector2d::Zero();
  Vector2d B = Vector2d::Zero();
  Vector2d K_PD = Vector2d::Zero();
  Vector2d alpha = Vector2d(0.01, 0.1);

  double dt{0.005};
  double e_1_k{0.0};
  double e_2_k{0.0};
  double x_1_kP1{0.0};
  double U{0.0};
  double T_u{1.0};
  double u_cmd{0.0};
  double U_filt{0.0};
  double U_dot{0.0};
  double U_ddot{0.0};

  EKF_RHONN()
  {
  }

  void eta_update(const Vector2d &eta_)
  {

    Eta.diagonal() << eta_[0], eta_[0], eta_[1], eta_[1];
  }

  void update()
  {
    weight_update();
    identification_update();
  }

  void set_chi(const Vector2d &chi_)
  {
    chi = chi_;
  }

  void set_chi_d(const Vector3d &chi_d_)
  {
    chi_d = chi_d_;
  }

  void weight_update()
  {

    estimation_error << chi[0] - x_1, chi[1] - x_2;

    S_chi << tanh(alpha[0] * chi[0]), tanh(alpha[1] * chi[1]);

    // Jacobianos de medición
    H << S_chi[0], 0.0,
        1.0, 0.0,
        0.0, S_chi[1],
        0.0, 1.0;

    PH = P * H;
    M = H.transpose() * PH + R;

    // Ganancias de Kalman

    K = M.ldlt().solve(PH.transpose()).transpose();

    // Ganancias efectivas de aprendizaje
    L = Eta * K;

    // Actualización de pesos
    W_kP1 = W + L * estimation_error;

    // Actualización de covarianzas: forma de Joseph

    A = I - L * H.transpose();

    P_kP1 = A * P * A.transpose() + L * R * L.transpose() + Q;

    // Corrección de simetría numérica
    P_kP1 = 0.5 * (P_kP1 + P_kP1.transpose()).eval();

    pending_update = true;
  }

  void identification_update()
  {

    x_1_kP1 = W[0] * S_chi[0] + W[1] + B[0] * chi[1];

    e_1_k = chi[0] - chi_d[0];

    e_2_k = (x_1_kP1 - chi_d[1] - e_1_k) / dt;

    D_k = -K_PD[0] * e_1_k - K_PD[1] * e_2_k;

    e_1_kP1 = e_1_k + dt * e_2_k;

    e_2_kP1 = e_2_k + dt * D_k;

    S_chi_1_kP1 = tanh(alpha[0] * (x_1_kP1));

    f_1_kP1 = W[0] * S_chi_1_kP1 + W[1];

    f_2_k = W[2] * S_chi_2 + W[3];

    e_1_kP2 = e_1_kP1 + dt * e_2_kP1;

    delta_k = chi_d[2] + e_1_kP2 - f_1_kP1;

    x_2_d_kP1 = 1.0 / B[0] * delta_k;

    U = 1.0 / B[1] * (x_2_d_kP1 - f_2_k);

    update_levant(U);
  }

  void update_x_2_kP1(const double &u_cmd)
  {

    x_2_kP1 = f_2_k + B[1] * u_cmd;
  }

  void update_W_and_P()
  {

    if (!pending_update)
    {
      return;
    }
    W = W_kP1;
    P = P_kP1;
    x_1 = x_1_kP1;
    x_2 = x_2_kP1;
  }

  void update_nominal_mass(const double &nom_mass_)
  {
    nom_mass = nom_mass_;
  }

 

  void set_levant_L(double L_)
  {
    L_lev = (L_ > 0.0) ? L_ : 1.0;
    const double L_1_2 = std::sqrt(L_lev);
    const double L_1_4 = std::sqrt(L_1_2);
    const double L_3_4 = L_1_2 * L_1_4;

    dt2_lev = dt * dt;
    dt3_lev = dt2_lev * dt;
    const double dt4 = dt2_lev * dt2_lev;

    k0_lev = dt * l0_lev * L_lev;
    k1_lev = dt * l1_lev * L_3_4;
    k2_lev = dt * l2_lev * L_1_2;

    c0_lev = dt4 * l0_lev * L_lev;
    c1_lev = dt3_lev * l1_lev * L_3_4;
    c2_lev = dt2_lev * l2_lev * L_1_2;
    c3_lev = dt * l3_lev * L_1_4;
  }

  void update_levant(double u_in)
  {
    if (!lev_initialized)
    {
      reset_levant(u_in);
      return;
    }

    const double b_k = w1_lev + dt * (z0_lev - u_in) + dt2_lev * z1_lev + dt3_lev * z2_lev;
    const double abs_b = std::abs(b_k);

    double y = 0.0;
    double xi = 0.0;
    double sgn_b = 0.0;

    if (abs_b <= c0_lev)
    {
      w1_lev = 0.0;
      xi = (c0_lev > 0.0) ? (b_k / c0_lev) : 0.0;
    }
    else
    {
      sgn_b = (b_k > 0.0) ? 1.0 : -1.0;
      xi = sgn_b;
      const double d = abs_b - c0_lev;
      y = std::sqrt(std::sqrt(d));

      for (int i = 0; i < 8; ++i)
      {
        const double y2 = y * y;
        const double y3 = y2 * y;
        const double f = y2 * y2 + c3_lev * y3 + c2_lev * y2 + c1_lev * y - d;
        if (std::abs(f) < 1e-12)
        {
          break;
        }
        const double df = 4.0 * y3 + 3.0 * c3_lev * y2 + 2.0 * c2_lev * y + c1_lev;
        y -= f / df;
      }

      const double y2 = y * y;
      w1_lev = sgn_b * y2 * y2;
    }

    z2_lev = z2_lev - k0_lev * xi;
    z1_lev = z1_lev + dt * z2_lev - k1_lev * sgn_b * y;
    z0_lev = z0_lev + dt * z1_lev - k2_lev * sgn_b * (y * y);

    U_filt = z0_lev;
    U_dot = z1_lev;
    U_ddot = z2_lev;
  }

private:
  Matrix4x2d H = Matrix4x2d::Zero();
  Matrix4x2d K = Matrix4x2d::Zero();
  Matrix4x2d L = Matrix4x2d::Zero();
  Matrix4x2d PH = Matrix4x2d::Zero();

  Matrix2d M = Matrix2d::Zero();
  Matrix4d A = Matrix4d::Identity();
  Matrix4d Eta = Matrix4d::Zero();
  Matrix4d P_kP1 = Matrix4d::Zero();
  Matrix4d I = Matrix4d::Identity();
  Vector4d W_kP1 = Vector4d::Zero();
  Vector2d S_chi = Vector2d::Zero();
  Vector3d chi_d = Vector3d::Zero();
  Vector2d chi = Vector2d::Zero();

  double L_lev{10.0};
  double l0_lev{1.1};
  double l1_lev{3.06};
  double l2_lev{4.16};
  double l3_lev{3.0};

  // Coeficientes precalculados (actualizar con set_levant_L si cambia dt o L)
  double dt2_lev{0.0};
  double dt3_lev{0.0};
  double k0_lev{0.0}, k1_lev{0.0}, k2_lev{0.0};
  double c0_lev{0.0}, c1_lev{0.0}, c2_lev{0.0}, c3_lev{0.0};

  double w1_lev{0.0};
  double z0_lev{0.0};
  double z1_lev{0.0};
  double z2_lev{0.0};
  bool lev_initialized{false};

  rclcpp::Time t_sw{0, 0, RCL_ROS_TIME};
  double t_alpha{0.0};
  double D_k{0.0};
  double e_1_kP1{0.0};
  double e_2_kP2{0.0};
  double S_chi_1_kP1{0.0};
  double f_1_kP1{0.0};
  double f_2_k{0.0};
  double e_1_kP2{0.0};
  double delta_k{0.0};
  double x_2_d_kP1{0.0};
  double nom_mass{2.0};

  bool pending_update = false;
  bool sw_flag{false};
  bool sw_flag_prev{false};
  double g{9.81};
};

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

    this->declare_parameter<std::vector<double>>("nn.x.P_1", {0.0, 0.0});
    this->declare_parameter<std::vector<double>>("nn.x.P_2", {0.0, 0.0});
    this->declare_parameter<std::vector<double>>("nn.x.Q_1", {0.0, 0.0});
    this->declare_parameter<std::vector<double>>("nn.x.Q_2", {0.0, 0.0});
    this->declare_parameter<std::vector<double>>("nn.x.eta", {0.6, 0.6});
    this->declare_parameter<std::vector<double>>("nn.x.R", {0.0, 0.0});
    this->declare_parameter<std::vector<double>>("nn.x.B", {0.0, 0.0});
    this->declare_parameter<std::vector<double>>("nn.x.k_pd", {200.0, 150.0});
    this->declare_parameter<std::vector<double>>("nn.x.lambda_chi", {0.9, 0.9});

    this->declare_parameter<std::vector<double>>("nn.y.P_1", {0.0, 0.0});
    this->declare_parameter<std::vector<double>>("nn.y.P_2", {0.0, 0.0});
    this->declare_parameter<std::vector<double>>("nn.y.Q_1", {0.0, 0.0});
    this->declare_parameter<std::vector<double>>("nn.y.Q_2", {0.0, 0.0});
    this->declare_parameter<std::vector<double>>("nn.y.eta", {0.6, 0.6});
    this->declare_parameter<std::vector<double>>("nn.y.R", {0.0, 0.0});
    this->declare_parameter<std::vector<double>>("nn.y.B", {0.0, 0.0});
    this->declare_parameter<std::vector<double>>("nn.y.k_pd", {200.0, 150.0});
    this->declare_parameter<std::vector<double>>("nn.y.lambda_chi", {0.9, 0.9});

    this->declare_parameter<std::vector<double>>("nn.z.P_1", {0.0, 0.0});
    this->declare_parameter<std::vector<double>>("nn.z.P_2", {0.0, 0.0});
    this->declare_parameter<std::vector<double>>("nn.z.Q_1", {0.0, 0.0});
    this->declare_parameter<std::vector<double>>("nn.z.Q_2", {0.0, 0.0});
    this->declare_parameter<std::vector<double>>("nn.z.eta", {0.6, 0.6});
    this->declare_parameter<std::vector<double>>("nn.z.R", {0.0, 0.0});
    this->declare_parameter<std::vector<double>>("nn.z.B", {0.0, 0.0});
    this->declare_parameter<std::vector<double>>("nn.z.k_pd", {200.0, 150.0});
    this->declare_parameter<std::vector<double>>("nn.z.lambda_chi", {0.9, 0.9});

    this->declare_parameter<double>("max_thrust", 41.7906);
    this->declare_parameter<double>("gravity", 9.81);
    this->declare_parameter<double>("dt", 0.005);
    this->declare_parameter<double>("mass", 2.0);
    this->declare_parameter<double>("T_u", 1.0);
    this->declare_parameter<bool>("nn_enable", false);

    auto kp_param = this->get_parameter("gains_position.kp").as_double_array();
    auto kv_param = this->get_parameter("gains_position.kv").as_double_array();

    auto x_P_1_param = this->get_parameter("nn.x.P_1").as_double_array();
    auto x_P_2_param = this->get_parameter("nn.x.P_2").as_double_array();
    auto x_Q_1_param = this->get_parameter("nn.x.Q_1").as_double_array();
    auto x_Q_2_param = this->get_parameter("nn.x.Q_2").as_double_array();
    auto x_R_param = this->get_parameter("nn.x.R_1").as_double_array();
    auto x_B_param = this->get_parameter("nn.x.B").as_double_array();
    auto x_eta_param = this->get_parameter("nn.x.eta").as_double_array();
    auto x_lambda_chi_param = this->get_parameter("nn.x.lambda_chi").as_double_array();
    auto x_k_pd_param = this->get_parameter("nn.x.k_pd").as_double_array();

    auto y_P_1_param = this->get_parameter("nn.y.P_1").as_double_array();
    auto y_P_2_param = this->get_parameter("nn.y.P_2").as_double_array();
    auto y_Q_1_param = this->get_parameter("nn.y.Q_1").as_double_array();
    auto y_Q_2_param = this->get_parameter("nn.y.Q_2").as_double_array();
    auto y_R_param = this->get_parameter("nn.y.R_1").as_double_array();
    auto y_B_param = this->get_parameter("nn.y.B").as_double_array();
    auto y_eta_param = this->get_parameter("nn.y.eta").as_double_array();
    auto y_lambda_chi_param = this->get_parameter("nn.y.lambda_chi").as_double_array();
    auto y_k_pd_param = this->get_parameter("nn.y.k_pd").as_double_array();

    auto z_P_1_param = this->get_parameter("nn.z.P_1").as_double_array();
    auto z_P_2_param = this->get_parameter("nn.z.P_2").as_double_array();
    auto z_Q_1_param = this->get_parameter("nn.z.Q_1").as_double_array();
    auto z_Q_2_param = this->get_parameter("nn.z.Q_2").as_double_array();
    auto z_R_param = this->get_parameter("nn.z.R_1").as_double_array();
    auto z_B_param = this->get_parameter("nn.z.B").as_double_array();
    auto z_eta_param = this->get_parameter("nn.z.eta").as_double_array();
    auto z_lambda_chi_param = this->get_parameter("nn.z.lambda_chi").as_double_array();
    auto z_k_pd_param = this->get_parameter("nn.z.k_pd").as_double_array();

    nn_enable = this->get_parameter("nn_enable").as_bool();
    max_thrust_ = this->get_parameter("max_thrust").as_double();
    m_nom = this->get_parameter("mass").as_double();
    g = this->get_parameter("gravity").as_double();
    dt = this->get_parameter("dt").as_double();
    T_u = this->get_parameter("T_u").as_double();

    x_lambda_chi << x_lambda_chi_param[0], x_lambda_chi_param[1];
    y_lambda_chi << y_lambda_chi_param[0], y_lambda_chi_param[1];
    z_lambda_chi << z_lambda_chi_param[0], z_lambda_chi_param[1];

    K_p = Vector3d(-kp_param[0], -kp_param[1], -kp_param[2]).asDiagonal();
    K_v = Vector3d(-kv_param[0], -kv_param[1], -kv_param[2]).asDiagonal();

    ekf_x.P.asDiagonal() << x_P_1_param[0], x_P_1_param[1], x_P_2_param[0], x_P_2_param[1];
    ekf_y.P.asDiagonal() << y_P_1_param[0], y_P_1_param[1], y_P_2_param[0], y_P_2_param[1];
    ekf_z.P.asDiagonal() << z_P_1_param[0], z_P_1_param[1], z_P_2_param[0], z_P_2_param[1];

    ekf_x.Q.asDiagonal() << x_Q_1_param[0], x_Q_1_param[1], x_Q_2_param[0], x_Q_2_param[1];
    ekf_y.Q.asDiagonal() << y_Q_1_param[0], y_Q_1_param[1], y_Q_2_param[0], y_Q_2_param[1];
    ekf_z.Q.asDiagonal() << z_Q_1_param[0], z_Q_1_param[1], z_Q_2_param[0], z_Q_2_param[1];

    ekf_x.R.asDiagonal() << x_R_param[0], x_R_param[1];
    ekf_y.R.asDiagonal() << y_R_param[0], y_R_param[1];
    ekf_z.R.asDiagonal() << z_R_param[0], z_R_param[1];

    ekf_x.eta_update(Vector2d(x_eta_param[0], x_eta_param[1]));
    ekf_y.eta_update(Vector2d(y_eta_param[0], y_eta_param[1]));
    ekf_z.eta_update(Vector2d(z_eta_param[0], z_eta_param[1]));

    ekf_x.set_levant_L(150.0);
    ekf_y.set_levant_L(150.0);
    ekf_z.set_levant_L(150.0);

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
            std::bind(&PositionControlRhonn::vehicle_local_position_callback, this, _1));

    desired_trajectory_ =
        this->create_subscription<ExtendedTrajectorySetpointV2>(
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
  rclcpp::Subscription<ExtendedTrajectorySetpointV2>::SharedPtr desired_trajectory_;
  rclcpp::Publisher<DesiredDirection>::SharedPtr ud_;
  rclcpp::Publisher<NeuralNetworkDebugV2>::SharedPtr nn_debug_pub_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_callback_handle_;
  rclcpp::TimerBase::SharedPtr rhonn_timer_;

  using SteadyClock = std::chrono::steady_clock;

  SteadyClock::time_point last_control_start_{};

  rcl_interfaces::msg::SetParametersResult parameters_callback(const std::vector<rclcpp::Parameter> &params)
  {
    rcl_interfaces::msg::SetParametersResult result;
    result.successful = true;

    for (const auto &param : params)
    {
      if (param.get_name() == "nn_enable")
      {
        nn_enable = param.as_bool();

        RCLCPP_INFO(this->get_logger(), "nn_enable = %s", nn_enable ? "true" : "false");
      }
      else
      {
        RCLCPP_WARN(this->get_logger(), "Parameter %s not recognized.", param.get_name().c_str());
      }
    }

    return result;
  }

  ExtendedTrajectorySetpointV2 reference_raw_{};
  DesiredDirection u_;

  EKF_RHONN ekf_x;
  EKF_RHONN ekf_y;
  EKF_RHONN ekf_z;

  Vector3d position_d{0.0, 0.0, -10.0},
      position_{Vector3d::Zero()},
      velocity_d{Vector3d::Zero()},
      velocity_{Vector3d::Zero()},
      acceleration_d{Vector3d::Zero()},
      acceleration_{Vector3d::Zero()},
      jerk_d{Vector3d::Zero()},
      e_p{Vector3d::Zero()},
      e_v{Vector3d::Zero()},
      e_a{Vector3d::Zero()},
      up{Vector3d::Zero()},
      ud{Vector3d::Zero()},
      up_d{Vector3d::Zero()},
      ud_d{Vector3d::Zero()},
      last_ud_hat{0.0f, 0.0f, -1.0f},
      ud_hat{Vector3d::Zero()},
      ud_hat_d{Vector3d::Zero()},
      mge_z;

  Vector2d x_lambda_chi{Vector2d::Zero()},
      y_lambda_chi{Vector2d::Zero()},
      z_lambda_chi{Vector2d::Zero()};

  Matrix3d K_p,
      K_v;

  rclcpp::Time last_ros_time_{0, 0, RCL_ROS_TIME},
      t_sw{0, 0, RCL_ROS_TIME},
      ros_now_{0, 0, RCL_ROS_TIME},
      t_{0, 0, RCL_ROS_TIME};

  const uint64_t timestamp{static_cast<uint64_t>(this->get_clock()->now().nanoseconds() / 1000)};

  double dt_control_real_{0.0},
      control_execution_us_{0.0},
      eps{0.0},
      ud_norm{0.0},
      last_ud_norm{0.0},
      u_cmd{0.0},
      max_thrust_{34.19},
      delta_k{0.0},
      msg_sample_time{0.0},
      dt_ros_{0.0},
      t_alpha{0.0},
      T_u{1.0},
      alpha{0.0},
      thrust_norm{0.0},
      dt_rx_real_{0.0},
      dt_px4_rx_{0.0},
      g{9.81},
      m_nom{0.0},
      dt{0.0},
      dt_px4_{0.0},
      u_min{0.0},
      u_pd{0.0},
      u_requested{0.0},
      chi_x_1_filtered{0.0},
      chi_y_1_filtered{0.0},
      chi_z_1_filtered{0.0},
      chi_x_2_filtered{0.0},
      chi_y_2_filtered{0.0},
      chi_z_2_filtered{0.0},
      chi_x_1{0.0},
      chi_y_1{0.0},
      chi_z_1{0.0},
      chi_x_2{0.0},
      chi_y_2{0.0},
      chi_z_2{0.0},
      u_neural_raw{0.0};

  bool nn_prediction_available_{false},
      control_clock_initialized_{false},
      vehicle_local_position_callback_flag{false},
      trajectory_callback_flag{false},
      rhonn_started_{false},
      sw_flag{false},
      sw_flag_prev{false},
      sw_start{true},
      nn_switch_on{false},
      nn_enable{false};

  SteadyClock::time_point last_rx_time_{};

  uint64_t last_rx_sample_us_{0},
      rx_count_{0},
      repeated_control_count_{0},
      nn_time_now{0},
      nn_time_diff{0},
      nn_time_last{0},
      timestamp_trajectory{0},
      timestamp_local_position{0},
      last_processed_sample_us{0};

  int64_t state_us{0},
      reference_us{0};

  NeuralNetworkDebugV2 nn_debug_msg;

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

  void trajectory_callback(const ExtendedTrajectorySetpointV2 &msg)
  {
    reference_raw_ = msg;
    timestamp_trajectory = msg.timestamp;
    trajectory_callback_flag = true;

    position_d << msg.position[0], msg.position[1], msg.position[2];
    velocity_d << msg.velocity[0], msg.velocity[1], msg.velocity[2];
    acceleration_d << msg.acceleration[0], msg.acceleration[1], msg.acceleration[2];
    jerk_d << msg.jerk[0], msg.jerk[1], msg.jerk[2];

    ekf_x.set_chi_d(Vector3d(msg.position[0], msg.position_kp1[0], msg.position_kp2[0]));
    ekf_y.set_chi_d(Vector3d(msg.position[1], msg.position_kp1[1], msg.position_kp2[1]));
    ekf_z.set_chi_d(Vector3d(msg.position[2], msg.position_kp1[2], msg.position_kp2[2]));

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

    // Estados medidos: Posición y velocidad en el marco de referencia NED (North-East-Down)
    chi_x_1 = msg.x;
    chi_y_1 = msg.y;
    chi_z_1 = -msg.z;

    chi_x_2 = msg.vx;
    chi_y_2 = msg.vy;
    chi_z_2 = -msg.vz;

    // Estados medidos filtrados

    ekf_x.set_chi(Vector2d(x_lambda_chi(0) * chi_x_1_filtered + (1.0 - x_lambda_chi(0)) * chi_x_1,
                           x_lambda_chi(1) * chi_x_2_filtered + (1.0 - x_lambda_chi(1)) * chi_x_2));

    ekf_y.set_chi(Vector2d(y_lambda_chi(0) * chi_y_1_filtered + (1.0 - y_lambda_chi(0)) * chi_y_1,
                           y_lambda_chi(1) * chi_y_2_filtered + (1.0 - y_lambda_chi(1)) * chi_y_2));

    ekf_z.set_chi(Vector2d(z_lambda_chi(0) * chi_z_1_filtered + (1.0 - z_lambda_chi(0)) * chi_z_1,
                           z_lambda_chi(1) * chi_z_2_filtered + (1.0 - z_lambda_chi(1)) * chi_z_2));

    // ***************************************************** //
    // Reconstrucción del estado del vehículo a partir de la información de PX4
    position_ << msg.x, msg.y, msg.z;
    velocity_ << msg.vx, msg.vy, msg.vz;
    acceleration_ << msg.ax, msg.ay, msg.az;

    timestamp_local_position = msg.timestamp_sample;

    // Convertir antes de restar para conservar el signo.
    state_us = static_cast<int64_t>(msg.timestamp_sample);

    reference_us = static_cast<int64_t>(timestamp_trajectory);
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

    u_min = -0.1 * m_nom * g;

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

      u_pd = ud_norm;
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

    ekf_x.update();
    ekf_y.update();
    ekf_z.update();

    u_neural_raw = m_nom * (ekf_z.U_filt + g);

    // u_requested = u_nn_s ? u_neural_raw : ud_norm;

    if (nn_switch_on)
    {
      alpha_update(ros_now_);
    }
    else
    {
      sw_flag = false;
      alpha = 0.0;
    }

    sw_flag_prev = sw_flag;

    u_requested = alpha * u_neural_raw + (1 - alpha) * u_pd;

    // Limitar tanto el comando neuronal como el PD.
    u_cmd = std::clamp(u_requested, 0.0, max_thrust_);

    // nn_debug_function();

    nn_prediction_available_ = true;

    // Normalización del thrust
    thrust_norm = u_cmd / max_thrust_;
    thrust_norm = std::clamp(thrust_norm, 0.0, 1.0);

    u_.t_d = -thrust_norm; // negativo porque el thrust es hacia abajo en NED
    u_.heading = reference_raw_.heading;
    u_.heading_rate = reference_raw_.heading_rate;

    ud_->publish(u_);

    control_execution_us_ = std::chrono::duration<double, std::micro>(SteadyClock::now() - control_start).count();
  }
  /*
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
      */
  void alpha_update(const rclcpp::Time t_)
  {
    sw_flag = true;

    if (sw_flag && !sw_flag_prev)
    {
      t_sw = t_;
    }

    t_alpha = (t_ - t_sw).seconds() / T_u;

    if (t_alpha <= 1.0)
    {
      alpha = 6 * pow(t_alpha, 5) - 15 * pow(t_alpha, 4) + 10 * pow(t_alpha, 3);
    }
    else
    {
      alpha = 1.0;
    }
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
