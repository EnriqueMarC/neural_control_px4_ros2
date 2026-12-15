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
#include <control_interfaces/msg/neural_network_debug.hpp>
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
    this->declare_parameter<double>("nn.w_13_s", 0.001);
    this->declare_parameter<double>("nn.w_23_s", 0.1);
    this->declare_parameter<double>("nn.dt", 0.01);
    this->declare_parameter<double>("mass", 2.0);
    this->declare_parameter<bool>("nn.u_nn_s", false);
    this->declare_parameter<bool>("nn.freeze_weights", false);
    this->declare_parameter<double>("max_thrust", 34.19);
    this->declare_parameter<double>("gravity", 9.81);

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
    auto w_13_s_param = this->get_parameter("nn.w_13_s").as_double();
    auto w_23_s_param = this->get_parameter("nn.w_23_s").as_double();
    auto u_nn_s_param = this->get_parameter("nn.u_nn_s").as_bool();
    auto dt_param = this->get_parameter("nn.dt").as_double();
    auto eta_param = this->get_parameter("nn.eta").as_double_array();
    auto mass = this->get_parameter("mass").as_double();
    g = this->get_parameter("gravity").as_double();
    max_thrust_ = this->get_parameter("max_thrust").as_double();

    u_nn_s = u_nn_s_param;
    eta << eta_param[0], eta_param[1];
    m_nom = mass;
    mge_z << 0, 0, g * m_nom;
    dt = dt_param;

    P_1_k << P_1_param[0], 0, 0, P_1_param[1];

    P_2_k << P_2_param[0], 0, 0, P_2_param[1];

    P_1_km1 = P_1_k;

    P_2_km1 = P_2_k;

    Q_1_k << Q_1_param[0], 0, 0, Q_1_param[1];

    Q_2_k << Q_2_param[0], 0, 0, Q_2_param[1];

    W_1_km1 << 100.0, 0.0;
    W_1_k = W_1_km1;

    W_2_km1 << 10.0, 0.0;
    W_2_k = W_2_km1;

    k_1 = k_1_param;
    k_2 = k_2_param;

    R_1_k = R_1_param;
    R_2_k = R_2_param;

    w13_s = w_13_s_param;
    w23_s = w_23_s_param;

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
    RCLCPP_INFO(this->get_logger(), "w_13_s: %.4f w_23_s: %.4f", w13_s, w23_s);

    // ************************************************* //
    // ************************************************* //
    // Definición de los grupos de callbacks y sus opciones
    auto state_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    auto control_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);

    rclcpp::SubscriptionOptions px4_options;
    rclcpp::SubscriptionOptions traj_options;

    px4_options.callback_group = state_group_;
    traj_options.callback_group = control_group_;

    // ************************************************* //
    // QoS settings

    auto px4_qos = rclcpp::QoS(rclcpp::QoSInitialization(RMW_QOS_POLICY_HISTORY_KEEP_LAST, 1));
    px4_qos.best_effort();
    px4_qos.transient_local();

    // ************************************************* //
    // Publishers

    ud_ = this->create_publisher<DesiredDirection>("desired_direction", 10);
    nn_debug_pub_ = this->create_publisher<NeuralNetworkDebug>("nn_debug", 10);

    // ************************************************* //
    // Subscriptions

    vehicle_local_pos_ = this->create_subscription<VehicleLocalPosition>(
        "fmu/out/vehicle_local_position_v1", px4_qos, std::bind(&PositionControlRhonn::vehicle_local_position_callback, this, _1), px4_options);

    desired_trajectory_ = this->create_subscription<ExtendedTrajectorySetpoint>(
        "desired_position", 1, std::bind(&PositionControlRhonn::trajectory_callback, this, _1), traj_options);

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
  rclcpp::Publisher<NeuralNetworkDebug>::SharedPtr nn_debug_pub_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_callback_handle_;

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

      else if (param.get_name() == "nn.k_1")
      {
        k_1 = param.as_double();

        RCLCPP_INFO(this->get_logger(), "k_1 = %.2f", k_1);
      }

      else if (param.get_name() == "nn.k_2")
      {
        k_2 = param.as_double();

        RCLCPP_INFO(this->get_logger(), "k_2 = %.2f", k_2);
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
      else if (param.get_name() == "nn.w_13_s")
      {
        w13_s = param.as_double();

        RCLCPP_INFO(this->get_logger(), "w_13_s = %.4f", w13_s);
      }

      else if (param.get_name() == "nn.w_23_s")
      {
        w23_s = param.as_double();

        RCLCPP_INFO(this->get_logger(), "w_23_s = %.4f", w23_s);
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
      else
      {
        RCLCPP_WARN(this->get_logger(), "Parameter %s not recognized.", param.get_name().c_str());
      }
    }

    return result;
  }

  ExtendedTrajectorySetpoint reference_raw_{};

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
  Vector2d W_1_k{Vector2d::Zero()}, W_2_k{Vector2d::Zero()}, W_1_km1{Vector2d::Zero()}, W_2_km1{Vector2d::Zero()};
  Matrix3d K_p, K_v;
  Matrix2d P_1_km1{Matrix2d::Zero()}, P_2_km1{Matrix2d::Zero()}, P_1_k{Matrix2d::Zero()}, P_2_k{Matrix2d::Zero()}, Q_1_k{Matrix2d::Zero()}, Q_2_k{Matrix2d::Zero()};
  Vector3d last_ud_hat{0.0f, 0.0f, -1.0f};
  Vector3d ud_hat{Vector3d::Zero()}, ud_hat_d{Vector3d::Zero()};
  Vector3d mge_z;
  Vector2d eta{Vector2d::Zero()};
  uint64_t timestamp_trajectory{0};
  uint64_t timestamp_local_position{0};
  uint64_t last_processed_sample_us{0};
  int64_t diff_t{0};
  bool u_nn_s{false};

  const uint64_t timestamp{static_cast<uint64_t>(this->get_clock()->now().nanoseconds() / 1000)};
  uint64_t nn_time_now{0};
  uint64_t nn_time_diff{0};
  uint64_t nn_time_last{0};
  double M_1_k{0.0}, M_2_k{0.0}, R_1_k{0.0}, R_2_k{0.0}, eps_1_k{0.0}, eps_2_k{0.0};
  double x_1_k{0.0}, x_2_k{0.0}, x_1_kM1{0.0}, x_2_kM1{0.0}, u_k{0.0};
  double chi_1{0.0}, chi_2{0.0}, S_chi_1{0.0}, S_chi_2{0.0}, S_chi_1_kM1{0.0};
  double chi_1d_k{0.0}, chi_1d_kM1{0.0}, chi_1d_kM2{0.0}, chi_2d_kM1{0.0};
  double e_2_k{0.0}, e_1_k{0.0}, e_1_kM1{0.0}, D_k{};
  double eps{0.0}, ud_norm{0.0}, last_ud_norm{0.0}, e_2_k_num{0.0};
  double vx1_hat{0.0}, vz_d_fd{0.0}, vz_d_msg{0.0}, u_neural_raw{0.0}, u_cmd{0.0};
  double S_chi_1_prev_{0.0};
  double S_chi_2_prev_{0.0};
  double max_thrust_{34.19};
  bool nn_prediction_available_{false};
  bool freeze_weights{false};

  double g = 9.81, m_nom{0.0}, w13_s{0.0}, w23_s{0.0};
  double k_1{0.0}, k_2{0.0}, dt{0.0};

  bool vehicle_local_position_callback_flag = false;
  bool trajectory_callback_flag = false;
  NeuralNetworkDebug nn_debug_msg;

  int nn_cycles_after_gap_ = 0;

  bool align_reference_to_state()
  {
    const int64_t state_us = static_cast<int64_t>(timestamp_local_position);

    const int64_t reference_us = static_cast<int64_t>(timestamp_trajectory);

    const double tau = static_cast<double>(state_us - reference_us) * 1e-6;

    // Límite de validez elegido para esta prueba de reconstrucción.
    // No equivale a una garantía de precisión.
    constexpr double max_shift_s = 0.100;

    if (!std::isfinite(tau) || std::abs(tau) > max_shift_s)
    {
      // RCLCPP_WARN_THROTTLE(
      //     this->get_logger(),
      //     *this->get_clock(),
      //     1000,
      //     "Referencia fuera de ventana: estado-ref=%+.3f ms."
      //     " Se omite este ciclo.",
      //     tau * 1000.0);

      return false;
    }

    const Vector3d p0(
        reference_raw_.position[0],
        reference_raw_.position[1],
        reference_raw_.position[2]);

    const Vector3d v0(
        reference_raw_.velocity[0],
        reference_raw_.velocity[1],
        reference_raw_.velocity[2]);

    const Vector3d a0(
        reference_raw_.acceleration[0],
        reference_raw_.acceleration[1],
        reference_raw_.acceleration[2]);

    const Vector3d j0(
        reference_raw_.jerk[0],
        reference_raw_.jerk[1],
        reference_raw_.jerk[2]);

    // Retorno explícito para materializar el resultado de Eigen.
    const auto position_at = [&](double s) -> Vector3d
    {
      return p0 + v0 * s + a0 * (0.5 * s * s) + j0 * (s * s * s / 6.0);
    };

    // Referencia completa en el instante de la muestra de estado.
    position_d = position_at(tau);

    velocity_d = v0 + a0 * tau + j0 * (0.5 * tau * tau);

    acceleration_d = a0 + j0 * tau;

    // Jerk constante dentro de esta aproximación cúbica local.
    jerk_d = j0;

    // Horizontes futuros anclados al MISMO instante del estado.
    const Vector3d p_next = position_at(tau + dt);
    const Vector3d p_next2 = position_at(tau + 2.0 * dt);

    // Conversión de coordenada NED a altura positiva.
    chi_1d_k = -position_d[2];
    chi_1d_kM1 = -p_next[2];
    chi_1d_kM2 = -p_next2[2];

    return true;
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

    // ***************************************************** //
    // Reconstrucción del estado del vehículo a partir de la información de PX4
    position_ << msg.x, msg.y, msg.z;
    velocity_ << msg.vx, msg.vy, msg.vz;
    acceleration_ << msg.ax, msg.ay, msg.az;

    timestamp_local_position = msg.timestamp_sample;

    // Convertir antes de restar para conservar el signo.
    const int64_t state_us =
        static_cast<int64_t>(msg.timestamp_sample);

    const int64_t reference_us =
        static_cast<int64_t>(timestamp_trajectory);

    // Desfase entre la muestra de estado y la referencia recibida.
    diff_t = state_us - reference_us;

    // Reconstruir la referencia antes de calcular cualquier error.
    if (!align_reference_to_state())
    {
      return;
    }

    RCLCPP_DEBUG(this->get_logger(), "trayectoria recibida");

    if (trajectory_callback_flag)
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
      DesiredDirection u_;

      const uint64_t timestamp_sample = this->get_clock()->now().nanoseconds() / 1000;

      u_.timestamp = timestamp;
      u_.timestamp_sample = timestamp_sample;

      u_.u.x = ud_hat[0];
      u_.u.y = ud_hat[1];
      u_.u.z = ud_hat[2];

      u_.u_d.x = ud_hat_d[0];
      u_.u_d.y = ud_hat_d[1];
      u_.u_d.z = ud_hat_d[2];

      // Cálculo del thrust neuronal (se sustituye por la norma de u_) Eq. 14

      nn_update_callback();

      u_.t_d = u_cmd; // nn_update_callback(ud_norm);

      ud_->publish(u_);
    }
    // ------------------------------------------------------------------
  }

  void trajectory_callback(const ExtendedTrajectorySetpoint &msg)
  {
    reference_raw_ = msg;
    timestamp_trajectory = msg.timestamp;
    trajectory_callback_flag = true;
  }

  void nn_update_callback()
  {

    if (!trajectory_callback_flag || !vehicle_local_position_callback_flag)
    {
      return;
    }

    // ---------------------------------------------------------------
    // 1. Intervalo entre muestras realmente utilizadas por la red.
    //    timestamp_local_position proviene de msg.timestamp_sample.
    // ---------------------------------------------------------------
    nn_time_now = timestamp_local_position;

    if (nn_time_last != 0 && nn_time_now > nn_time_last)
    {
      nn_time_diff = nn_time_now - nn_time_last;
    }
    else
    {
      nn_time_diff = 0;
    }

    nn_time_last = nn_time_now;
    const double dt_sample_s = static_cast<double>(nn_time_diff) * 1e-6;

    // Tolerancia de diagnóstico: ±20 % del período nominal.
    // Para dt=0.005, acepta intervalos entre 4 y 6 ms.
    const bool nn_interval_valid = nn_time_diff > 0 && std::abs(dt_sample_s - dt) <= 0.20 * dt;

    // ---------------------------------------------------------------
    // 2. Activaciones actuales.
    //    Se utilizarán para predecir el siguiente estado.
    // ---------------------------------------------------------------
    S_chi_1 = tanh(0.01 * chi_1);
    S_chi_2 = tanh(0.01 * chi_2);

    // ---------------------------------------------------------------
    // 3. Errores de identificación.
    //    x_1_k y x_2_k son las predicciones del ciclo anterior.
    //    En la primera ejecución todavía no son predicciones válidas;
    //    por eso no se emplean para actualizar los pesos en ese ciclo.
    // ---------------------------------------------------------------
    eps_1_k = chi_1 - x_1_k;
    eps_2_k = chi_2 - x_2_k;

    // ---------------------------------------------------------------
    // ---------------------------------------------------------------
    // 4. Actualización de pesos.
    //
    // eps_1_k y eps_2_k comparan la medida actual con las
    // predicciones guardadas en el ciclo anterior.
    //
    // Usar las activaciones que generaron esas predicciones.
    // ---------------------------------------------------------------

    // Por defecto, conservar pesos y covarianzas.
    // Esto cubre inicio, congelación e intervalos no válidos.
    W_1_k = W_1_km1;
    W_2_k = W_2_km1;

    P_1_k = P_1_km1;
    P_2_k = P_2_km1;

    K_1_k.setZero();
    K_2_k.setZero();

    const bool adapt_weights =
        nn_prediction_available_ &&
        nn_interval_valid &&
        !freeze_weights;

    if (adapt_weights)
    {
      H_1_k << S_chi_1_prev_, 1.0;
      H_2_k << S_chi_2_prev_, 1.0;

      M_1_k = H_1_k.transpose() * P_1_km1 * H_1_k + R_1_k;
      M_2_k = H_2_k.transpose() * P_2_km1 * H_2_k + R_2_k;

      K_1_k = (P_1_km1 * H_1_k) / M_1_k;
      K_2_k = (P_2_km1 * H_2_k) / M_2_k;

      W_1_k = W_1_km1 + eta[0] * K_1_k * eps_1_k;
      W_2_k = W_2_km1 + eta[1] * K_2_k * eps_2_k;

      // Se conserva tu fórmula actual de covarianza en este paso.
      P_1_k =
          P_1_km1 - K_1_k * H_1_k.transpose() * P_1_km1 + Q_1_k;

      P_2_k =
          P_2_km1 - K_2_k * H_2_k.transpose() * P_2_km1 + Q_2_k;
    }
    else
    {
      W_2_k = W_2_km1;
      P_2_k = P_2_km1;
      K_2_k.setZero();
    }

    // ---------------------------------------------------------------
    // 5. Predicción de posición con las activaciones actuales.
    // ---------------------------------------------------------------
    // PRUEBA TEMPORAL: cinemática de posición con identidad exacta.
    // Requiere S_chi_1 = 0.01 * chi_1.

    x_1_kM1 = W_1_k[0] * S_chi_1 + W_1_k[1] + w13_s * chi_2;
    P_1_km1 = P_1_k;
    P_2_km1 = P_2_k;

    // ---------------------------------------------------------------
    // 6. Variables de diagnóstico existentes.
    // ---------------------------------------------------------------
    vx1_hat = (chi_1 - chi_1d_k) / dt;
    vz_d_fd = (chi_1d_kM1 - chi_1d_k) / dt;
    vz_d_msg = -velocity_d[2];

    // ---------------------------------------------------------------
    // 7. Errores y dinámica deseada.
    //    Se conserva el período nominal dt del modelo.
    // ---------------------------------------------------------------
    e_1_k = x_1_k - chi_1d_k;

    e_2_k_num = x_1_kM1 - chi_1d_kM1 - e_1_k;

    e_2_k = e_2_k_num / dt;

    e_1_kM1 = e_1_k + dt * e_2_k;

    D_k = -k_1 * e_1_k - k_2 * e_2_k;

    S_chi_1_kM1 = tanh(0.01 * x_1_kM1);

    // ---------------------------------------------------------------
    // 8. Velocidad virtual deseada y empuje neuronal.
    // ---------------------------------------------------------------
    chi_2d_kM1 = (dt * (e_2_k + dt * D_k) + chi_1d_kM2 + e_1_kM1 - W_1_k[0] * S_chi_1_kM1 - W_1_k[1]) / w13_s;

    u_neural_raw = m_nom * (g + (chi_2d_kM1 - W_2_k[0] * S_chi_2 - W_2_k[1]) / w23_s);

    // ---------------------------------------------------------------
    // 9. Selección del empuje.
    //    Para esta prueba mantener nn.u_nn_s = false.
    // ---------------------------------------------------------------

    // Seleccionar el comando solicitado.
    const double u_requested = u_nn_s ? u_neural_raw : ud_norm;

    // Limitar tanto el comando neuronal como el PD.
    u_cmd = std::clamp(u_requested, 0.0, max_thrust_);

    // ---------------------------------------------------------------
    // 10. Predicción de velocidad con entradas actuales.
    // ---------------------------------------------------------------
    x_2_kM1 = W_2_k[0] * S_chi_2 + W_2_k[1] + w23_s * (-g + u_cmd / m_nom);

    // RCLCPP_INFO_THROTTLE(
    //     this->get_logger(), *this->get_clock(), 1000,
    //     "Empuje: solicitado=%.3f N | limitado=%.3f N | "
    //     "modo=%s | pesos=%s",
    //     u_requested,
    //     u_cmd,
    // u_nn_s ? "NN" : "PD",
    // freeze_weights ? "CONGELADOS" : "ADAPTANDO");
    // Publicar antes de reemplazar las predicciones evaluadas.
    nn_debug_function();

    // ---------------------------------------------------------------
    // 11. Guardar pesos y predicciones para el siguiente ciclo.
    // ---------------------------------------------------------------
    W_1_km1 = W_1_k;
    W_2_km1 = W_2_k;

    x_1_k = x_1_kM1;
    x_2_k = x_2_kM1;

    // Guardar las activaciones que generaron estas predicciones.
    S_chi_1_prev_ = S_chi_1;
    S_chi_2_prev_ = S_chi_2;

    nn_prediction_available_ = true;
  }

  void nn_debug_function()
  {

    nn_debug_msg.timestamp = static_cast<uint64_t>(this->get_clock()->now().nanoseconds() / 1000);
    nn_debug_msg.timestamp_sample = timestamp_local_position;
    nn_debug_msg.w_1[0] = W_1_k[0];
    nn_debug_msg.w_1[1] = W_1_k[1];
    nn_debug_msg.w_2[0] = W_2_k[0];
    nn_debug_msg.w_2[1] = W_2_k[1];
    nn_debug_msg.chi[0] = chi_1;
    nn_debug_msg.chi[1] = chi_2;
    nn_debug_msg.chi_d[0] = chi_1d_k;
    nn_debug_msg.chi_d[1] = chi_1d_kM1;
    nn_debug_msg.chi_d[2] = chi_1d_kM2;
    nn_debug_msg.s_chi[0] = S_chi_1;
    nn_debug_msg.s_chi[1] = S_chi_2;
    nn_debug_msg.eps[0] = eps_1_k;
    nn_debug_msg.eps[1] = eps_2_k;
    nn_debug_msg.error[0] = e_1_k;
    nn_debug_msg.error[1] = e_2_k;
    nn_debug_msg.x[0] = x_1_k;
    nn_debug_msg.x[1] = x_2_k;
    nn_debug_msg.x_1_km1 = x_1_kM1;
    nn_debug_msg.u_nn = u_neural_raw;
    nn_debug_msg.u_norm = ud_norm;
    nn_debug_msg.s_chi_1_km1 = S_chi_1_kM1;
    nn_debug_msg.chi_2d_km1 = chi_2d_kM1;
    nn_debug_msg.e_2_k_num = e_2_k_num;
    nn_debug_msg.vx1_hat = vx1_hat;
    nn_debug_msg.vz_d_fd = vz_d_fd;
    nn_debug_msg.vz_d_msg = vz_d_msg;

    nn_debug_msg.kalman_gain_1[0] = K_1_k[0];
    nn_debug_msg.kalman_gain_1[1] = K_1_k[1];
    nn_debug_msg.kalman_gain_2[0] = K_2_k[0];
    nn_debug_msg.kalman_gain_2[1] = K_2_k[1];
    nn_debug_msg.dt_real = static_cast<double>(nn_time_diff) * 1e-6;

    nn_debug_pub_->publish(nn_debug_msg);
  }
};

int main(int argc, char *argv[])
{
  std::cout << "Position RHONN based control node..." << std::endl;
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<PositionControlRhonn>());
  rclcpp::shutdown();
  return 0;
}