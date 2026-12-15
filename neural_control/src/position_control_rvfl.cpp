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
#include <control_interfaces/msg/rvfl_neural_network_debug.hpp>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <cmath>
#include <random>

using namespace std::chrono_literals;
using namespace px4_msgs::msg;
using namespace Eigen;
using namespace std;
using namespace geometry_msgs::msg;
using namespace control_interfaces::msg;
using std::placeholders::_1;

class PositionControlRvfl : public rclcpp::Node
{
public:
  PositionControlRvfl()
      : Node("position_control_rvfl")
  {
    // ------------------------------------------------- //
    // Parámetros del sistema

    this->declare_parameter<std::vector<double>>("gains_position.kp", {0.0, 0.0, 0.0});
    this->declare_parameter<std::vector<double>>("gains_position.kv", {0.0, 0.0, 0.0});

    this->declare_parameter<int>("nn.n_neurons", 5);
    this->declare_parameter<int>("nn.n_inputs", 2);
    this->declare_parameter<std::vector<double>>("nn.k_N_vec", {0.1, 0.1});
    this->declare_parameter<double>("nn.dt", 0.01);
    this->declare_parameter<double>("mass", 2.0);
    this->declare_parameter<bool>("nn.u_nn_s", false);
    this->declare_parameter<double>("max_thrust", 34.19);
    this->declare_parameter<double>("gravity", 9.81);
    this->declare_parameter<double>("nn.k_s", 5.0);
    this->declare_parameter<double>("nn.sigma_z", 0.0);
    this->declare_parameter<double>("nn.lambda_z", 0.1);
    this->declare_parameter<double>("nn.beta", 1.0);
    this->declare_parameter<double>("nn.enable_compensation", 0.0);
    this->declare_parameter<double>("nn.A_dist_limit", 1.0);
    this->declare_parameter<double>("nn.b_dist_limit", 0.1);

    auto k_N_param = this->get_parameter("nn.k_N_vec").as_double_array();
    auto sigma_z_param = this->get_parameter("nn.sigma_z").as_double();
    auto kp_param = this->get_parameter("gains_position.kp").as_double_array();
    auto kv_param = this->get_parameter("gains_position.kv").as_double_array();

    beta = this->get_parameter("nn.beta").as_double();
    max_thrust_ = this->get_parameter("max_thrust").as_double();
    u_nn_s = this->get_parameter("nn.u_nn_s").as_bool();
    m_nom = this->get_parameter("mass").as_double();
    dt = this->get_parameter("nn.dt").as_double();
    g = this->get_parameter("gravity").as_double();

    n_neurons = this->get_parameter("nn.n_neurons").as_int();
    n_inputs = this->get_parameter("nn.n_inputs").as_int();
    k_s = this->get_parameter("nn.k_s").as_double();
    lambda_z = this->get_parameter("nn.lambda_z").as_double();
    enable_compensation = this->get_parameter("nn.enable_compensation").as_double();
    A_dist_limit = this->get_parameter("nn.A_dist_limit").as_double();
    b_dist_limit = this->get_parameter("nn.b_dist_limit").as_double();
    mge_z << 0, 0, g * m_nom;

    K_p << -kp_param[0], 0, 0,
        0, -kp_param[1], 0,
        0, 0, -kp_param[2];

    K_v << -kv_param[0], 0, 0,
        0, -kv_param[1], 0,
        0, 0, -kv_param[2];

    // ************************************************* //
    // Inicialización de la red neuronal
    // n_variables = n_neurons + n_inputs + 1;
    n_variables = n_neurons + 1;

    sigma_z = VectorXd::Zero(n_variables);
    W_hat_z = VectorXd::Zero(n_variables);
    k_N_vec = VectorXd::Zero(n_inputs);
    x_bar_z = VectorXd::Zero(n_inputs);
    phi_z = VectorXd::Zero(n_variables);
    n_arg = VectorXd::Zero(n_neurons);
    S = VectorXd::Zero(n_neurons);
    x_z = VectorXd::Zero(n_inputs);

    k_N = MatrixXd::Zero(n_inputs, n_inputs);

    for (int i = 0; i < n_inputs; i++)
    {
      k_N(i, i) = k_N_param[i];
    }

    for (int i = 0; i < n_variables; i++)
    {
      sigma_z(i) = sigma_z_param;
    }

    std::mt19937 generador(42); // Semilla inicial

    std::uniform_real_distribution<double> distribucion_A(-A_dist_limit, A_dist_limit);

    // Inicialización de la matriz D_N y el vector S con valores aleatorios
    D_N = MatrixXd::Zero(n_neurons, n_inputs);
    b = VectorXd::Zero(n_neurons);
    std::cout << "Pesos fijos: " << std::endl;
    for (int i = 0; i < n_neurons; ++i)
    {
      for (int j = 0; j < n_inputs; ++j)
      {
        D_N(i, j) = distribucion_A(generador);
        std::cout << D_N(i, j) << "\t";
      }
      std::cout << std::endl;
    }

    generador.seed(43);
    std::uniform_real_distribution<double> distribucion_b(-b_dist_limit, b_dist_limit);

    for (int i = 0; i < n_neurons; ++i)
    {
      b(i) = distribucion_b(generador);
    }

    // ************************************************* //
    RCLCPP_INFO(this->get_logger(), "Kp: [%.2f, %.2f, %.2f]", K_p(0, 0), K_p(1, 1), K_p(2, 2));
    RCLCPP_INFO(this->get_logger(), "Kv: [%.2f, %.2f, %.2f]", K_v(0, 0), K_v(1, 1), K_v(2, 2));
    RCLCPP_INFO(this->get_logger(), "nn.n_neurons = %d", n_neurons);
    RCLCPP_INFO(this->get_logger(), "nn.n_inputs = %d", n_inputs);
    RCLCPP_INFO(this->get_logger(), "nn.k_N_vec = [%.2f, %.2f]", k_N(0, 0), k_N(1, 1));
    RCLCPP_INFO(this->get_logger(), "nn.dt = %.4f", dt);
    RCLCPP_INFO(this->get_logger(), "nn.k_s = %.2f", k_s);
    RCLCPP_INFO(this->get_logger(), "nn.lambda_z = %.4f", lambda_z);
    RCLCPP_INFO(this->get_logger(), "nn.sigma_z = %.2f", sigma_z_param);
    RCLCPP_INFO(this->get_logger(), "mass = %.2f", m_nom);
    RCLCPP_INFO(this->get_logger(), "gravity = %.2f", g);
    RCLCPP_INFO(this->get_logger(), "max_thrust = %.2f", max_thrust_);
    RCLCPP_INFO(this->get_logger(), "u_nn_s = %s", u_nn_s ? "true" : "false");

    // ************************************************* //
    // QoS settings

    auto px4_qos = rclcpp::QoS(rclcpp::QoSInitialization(RMW_QOS_POLICY_HISTORY_KEEP_LAST, 1));
    px4_qos.best_effort();
    px4_qos.transient_local();

    // ************************************************* //
    // Publishers

    ud_ = this->create_publisher<DesiredDirection>("desired_direction", 10);
    nn_debug_pub_ = this->create_publisher<RVFLNeuralNetworkDebug>("nn_debug", 10);

    // ************************************************* //
    // Subscriptions

    vehicle_local_pos_ =
        this->create_subscription<VehicleLocalPosition>(
            "fmu/out/vehicle_local_position_v1",
            px4_qos,
            std::bind(&PositionControlRvfl::vehicle_local_position_callback, this, _1));

    desired_trajectory_ =
        this->create_subscription<ExtendedTrajectorySetpoint>(
            "desired_position",
            1,
            std::bind(&PositionControlRvfl::trajectory_callback, this, _1));

    // ************************************************* //
    // Callback para parámetros dinámicos

    param_callback_handle_ = this->add_on_set_parameters_callback(std::bind(&PositionControlRvfl::parameters_callback, this, std::placeholders::_1));

    // nn_update_timer = this->create_wall_timer(1ms,std::bind(&PositionControlRvfl::nn_update_callback,this));
  }

private:
  // rclcpp::TimerBase::SharedPtr nn_update_timer;

  rclcpp::Subscription<VehicleLocalPosition>::SharedPtr vehicle_local_pos_;
  rclcpp::Subscription<ExtendedTrajectorySetpoint>::SharedPtr desired_trajectory_;
  rclcpp::Publisher<DesiredDirection>::SharedPtr ud_;
  rclcpp::Publisher<RVFLNeuralNetworkDebug>::SharedPtr nn_debug_pub_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_callback_handle_;
  rclcpp::CallbackGroup::SharedPtr state_group_;
  rclcpp::CallbackGroup::SharedPtr control_group_;
  rclcpp::CallbackGroup::SharedPtr rvfl_nn_group_;
  rclcpp::TimerBase::SharedPtr rvfl_timer_;

  rclcpp::SubscriptionOptions px4_options;
  rclcpp::SubscriptionOptions traj_options;
  rclcpp::SubscriptionOptions rvfl_nn_options;

  // ************************************************* //
  // Actualización de parámetros dinámicos
  rcl_interfaces::msg::SetParametersResult parameters_callback(const std::vector<rclcpp::Parameter> &params)
  {
    rcl_interfaces::msg::SetParametersResult result;

    for (const auto &param : params)
    {
      if (param.get_name() == "nn.n_neurons" || param.get_name() == "nn.n_inputs")
      {
        result.successful = false;
        result.reason =
            "Las dimensiones de la red requieren reiniciar el nodo.";
        return result;
      }
    }
    result.successful = true;

    for (const auto &param : params)
    {
      if (param.get_name() == "nn.u_nn_s")
      {
        u_nn_s = param.as_bool();

        RCLCPP_INFO(this->get_logger(), "u_nn_s = %s", u_nn_s ? "true" : "false");
      }

      else if (param.get_name() == "nn.dt")
      {
        dt = param.as_double();

        RCLCPP_INFO(this->get_logger(), "dt = %.4f", dt);
      }
      else if (param.get_name() == "nn.sigma_z")
      {
        double sigma_z_param = param.as_double();

        for (int i = 0; i < (n_variables); i++)
        {
          sigma_z(i) = sigma_z_param;
        }

        RCLCPP_INFO(this->get_logger(), "sigma_z = %.4f", sigma_z_param);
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
      else if (param.get_name() == "nn.k_N_vec")
      {
        auto k_N_param = param.as_double_array();
        k_N << k_N_param[0], 0,
            0, k_N_param[1];

        RCLCPP_INFO(this->get_logger(), "k_N: [%.2f, %.2f]", k_N(0, 0), k_N(1, 1));
      }
      else if (param.get_name() == "nn.k_s")
      {
        k_s = param.as_double();

        RCLCPP_INFO(this->get_logger(), "k_s = %.2f", k_s);
      }
      else if (param.get_name() == "nn.lambda_z")
      {
        lambda_z = param.as_double();

        RCLCPP_INFO(this->get_logger(), "lambda_z = %.4f", lambda_z);
      }
      else if (param.get_name() == "nn.enable_compensation")
      {
        enable_compensation = param.as_double();

        RCLCPP_INFO(this->get_logger(), "enable_compensation = %.2f", enable_compensation);
      }
      else if (param.get_name() == "nn.beta")
      {
        beta = param.as_double();

        RCLCPP_INFO(this->get_logger(), "beta = %.2f", beta);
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
  DesiredDirection u_;

  Matrix3d K_p, K_v;
  Vector3d last_ud_hat{0.0f, 0.0f, -1.0f};
  Vector3d ud_hat{Vector3d::Zero()}, ud_hat_d{Vector3d::Zero()};
  Vector3d mge_z;

  using SteadyClock = std::chrono::steady_clock;

  double max_thrust_{0.0};
  double u_requested{0.0};
  double u_cmd{0.0};
  double ud_norm{0.0};
  double eps{0.0};
  double dt{0.0};
  double g{9.81};
  double m_nom{0.0};
  double nn_time_now{0.0};
  double nn_time_last{0.0};
  double nn_time_diff{0.0};

  // NN RVFL variables
  double e_z{0.0};
  double e_vz{0.0};
  double u_nn{0.0};
  double u_rvfl;
  double lambda_z;
  double k_s;
  double Delta_hat_z;
  double v_z;
  double a_r;
  double A_dist_limit;
  double b_dist_limit;
  double s_z;
  double u_pd;
  double beta;
  double enable_compensation{0.0};
  uint16_t n_neurons{5};
  uint16_t n_inputs{2};

  std::chrono::steady_clock::time_point last_steady_time_{};

  SteadyClock::time_point last_ros_time_{};
  SteadyClock::time_point ros_now{};
  bool first_measurement_{true};

  // Intervalos medidos en segundos
  double dt_steady_{0.0};
  double dt_ros_{0.0};

  VectorXd phi_z;
  VectorXd S;
  VectorXd k_N_vec;
  VectorXd x_bar_z;
  VectorXd x_z;
  VectorXd b;
  VectorXd n_arg;
  VectorXd W_hat_z;
  VectorXd sigma_z;
  MatrixXd D_N;
  MatrixXd k_N;
  int n_variables;

  uint64_t timestamp_trajectory{0};
  uint64_t timestamp_local_position{0};
  uint64_t last_processed_sample_us{0};
  int64_t diff_t{0};
  bool u_nn_s{false};

  const uint64_t timestamp{static_cast<uint64_t>(this->get_clock()->now().nanoseconds() / 1000)};

  bool vehicle_local_position_callback_flag = false;
  bool trajectory_callback_flag = false;
  bool rvfl_started_{false};
  RVFLNeuralNetworkDebug nn_debug_msg;

  int nn_cycles_after_gap_ = 0;

  void trajectory_callback(const ExtendedTrajectorySetpoint &msg)
  {
    reference_raw_ = msg;
    timestamp_trajectory = msg.timestamp;
    trajectory_callback_flag = true;

    position_d << msg.position[0], msg.position[1], msg.position[2];
    velocity_d << msg.velocity[0], msg.velocity[1], msg.velocity[2];
    acceleration_d << msg.acceleration[0], msg.acceleration[1], msg.acceleration[2];
    jerk_d << msg.jerk[0], msg.jerk[1], msg.jerk[2];

    tryStartRVFL();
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

    // ***************************************************** //
    // Reconstrucción del estado del vehículo a partir de la información de PX4
    position_ << msg.x, msg.y, msg.z;
    velocity_ << msg.vx, msg.vy, msg.z_deriv;
    acceleration_ << msg.ax, msg.ay, msg.az;

    timestamp_local_position = msg.timestamp_sample;

    // Convertir antes de restar para conservar el signo.
    const int64_t state_us = static_cast<int64_t>(msg.timestamp_sample);

    const int64_t reference_us = static_cast<int64_t>(timestamp_trajectory);

    // Desfase entre la muestra de estado y la referencia recibida.
    diff_t = state_us - reference_us;

    // ------------------------------------------------------------------

    tryStartRVFL();

    if (rvfl_started_)
    {
      rvfl_nn_control_update();
    }
  }

  void tryStartRVFL()
  {
    if (rvfl_started_)
      return;

    if (!vehicle_local_position_callback_flag ||
        !trajectory_callback_flag)
      return;

    rvfl_started_ = true;

    RCLCPP_INFO(
        this->get_logger(),
        "RVFL iniciada: PX4 y trayectoria disponibles");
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

    const uint64_t timestamp_sample = this->get_clock()->now().nanoseconds() / 1000;

    u_.timestamp = static_cast<uint64_t>(this->get_clock()->now().nanoseconds() / 1000);
    u_.timestamp_sample = timestamp_sample;

    u_.u.x = ud_hat[0];
    u_.u.y = ud_hat[1];
    u_.u.z = ud_hat[2];

    u_.u_d.x = ud_hat_d[0];
    u_.u_d.y = ud_hat_d[1];
    u_.u_d.z = ud_hat_d[2];
  }

  void rvfl_nn_control_update()
  {

    if (!trajectory_callback_flag || !vehicle_local_position_callback_flag)
    {
      return;
    }

    // trajectory_callback_flag = false;
    // vehicle_local_position_callback_flag = false;

    const auto steady_now = std::chrono::steady_clock::now();
    ros_now = SteadyClock::now();

    if (first_measurement_)
    {
      last_steady_time_ = steady_now;
      last_ros_time_ = ros_now;
      first_measurement_ = false;
      return;
    }

    dt_steady_ = std::chrono::duration<double>(steady_now - last_steady_time_).count();

    dt_ros_ = std::chrono::duration<double>(ros_now - last_ros_time_).count();

    if (dt_ros_ == 0.0)
    {
      return;
    }

    last_steady_time_ = steady_now;
    last_ros_time_ = ros_now;

    // Calcula el control de posición PD base.
    desired_force_direction_and_thrust();

    // Cálculo del thrust neuronal (se sustituye por la norma de u_) Eq. 14

    e_z = e_p[2];
    e_vz = e_v[2];
    v_z = velocity_[2];

    a_r = acceleration_d[2] - lambda_z * e_vz;

    x_z << v_z, a_r;

    x_bar_z = k_N * x_z;

    // ---------------------------------------------------------------
    // Cálculo del argumento de la función de activación
    n_arg = D_N * x_bar_z + b;

    // Cálculo de la función de activación (tanh) para cada neurona
    for (int i = 0; i < n_neurons; i++)
    {
      S[i] = std::tanh(0.5 * beta * n_arg[i]);
    }

    // phi_z << x_bar_z, S, 1.0;

    phi_z << S, 1.0;

    // ---------------------------------------------------------------
    // Cálculo de la salida de la red neuronal
    Delta_hat_z = W_hat_z.transpose() * phi_z;

    // ---------------------------------------------------------------
    // Cálculo del error filtrado
    s_z = e_vz + lambda_z * e_z;

    // ---------------------------------------------------------------
    // Cálculo del control neuronal
    u_pd = m_nom * (g - a_r) + k_s * s_z;
    u_nn = Delta_hat_z * enable_compensation;

    u_rvfl = u_pd + u_nn;

    // Seleccionar el comando solicitado.
    const double u_requested = u_nn_s ? u_rvfl : ud_norm;

    // Limitar tanto el comando neuronal como el PD.
    u_cmd = std::clamp(u_requested, 0.0, max_thrust_);

    nn_debug_function();

    const bool adaptation_enabled = u_nn_s && (enable_compensation == 1.0);
    const bool thrust_limit = (u_rvfl < max_thrust_) && (u_rvfl > 0.0);

    if (adaptation_enabled && thrust_limit)
    {
      // Actualización de los pesos de la red neuronal
      W_hat_z += dt * sigma_z.cwiseProduct(phi_z) * s_z;
    }
    else if (!adaptation_enabled)
    {
      W_hat_z = VectorXd::Zero(n_variables);
    }

    // Normalización del thrust
    float thrust_norm = u_cmd / max_thrust_;
    thrust_norm = std::clamp(thrust_norm, 0.0f, 1.0f);

    u_.t_d = -thrust_norm; // negativo porque el thrust es hacia abajo en NED
    u_.heading = reference_raw_.heading;
    u_.heading_rate = reference_raw_.heading_rate;
    ud_->publish(u_);
  }

  void nn_debug_function()
  {
    nn_debug_msg.timestamp = static_cast<uint64_t>(this->get_clock()->now().nanoseconds() / 1000);
    nn_debug_msg.timestamp_sample = timestamp_local_position;

    nn_debug_msg.u_rvfl = u_rvfl;
    nn_debug_msg.u_norm = ud_norm;
    nn_debug_msg.u_pd = u_pd;
    nn_debug_msg.dt_real = dt_ros_;
    nn_debug_msg.u_nn = u_nn;

    for (int i = 0; i < n_variables; i++)
    {
      nn_debug_msg.phi[i] = phi_z[i];
      nn_debug_msg.w[i] = W_hat_z[i];
      if (i < n_neurons)
      {
        nn_debug_msg.activation_function[i] = S[i];
      }
    }
    nn_debug_msg.x_z[0] = v_z;
    nn_debug_msg.x_z[1] = a_r;

    nn_debug_msg.s = s_z;
    nn_debug_msg.e_p[2] = e_z;
    nn_debug_msg.e_v[2] = e_vz;

    nn_debug_pub_->publish(nn_debug_msg);
  }
};

int main(int argc, char *argv[])
{
  std::cout << "Position RVFL based control node..." << std::endl;

  rclcpp::init(argc, argv);

  auto node = std::make_shared<PositionControlRvfl>();

  rclcpp::executors::SingleThreadedExecutor executor;

  executor.add_node(node);
  executor.spin();

  executor.remove_node(node);

  rclcpp::shutdown();

  return 0;
}