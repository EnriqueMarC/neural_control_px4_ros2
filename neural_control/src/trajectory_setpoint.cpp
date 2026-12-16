#include <memory>
#include <chrono>
#include "rclcpp/rclcpp.hpp"
#include <px4_msgs/msg/trajectory_setpoint.hpp>
#include <px4_msgs/msg/vehicle_local_position.hpp>
#include <algorithm>
#include <cmath>
#include <numbers>
#include <control_interfaces/msg/extended_trajectory_setpoint.hpp>

using namespace std::chrono_literals;
using namespace px4_msgs::msg;
using namespace control_interfaces::msg;
using namespace std;
using std::placeholders::_1;

class TrajectorySp : public rclcpp::Node
{
public:
    TrajectorySp()
        : Node("trajectory_setpoint")
    {
        // ---------------------------- Parámetros ---------------------------------- //

        this->declare_parameter<double>("circulo.Radio", 1.0);
        this->declare_parameter<double>("Periodo", 50.0);
        this->declare_parameter<double>("t_r", 5.0);
        this->declare_parameter<double>("a_z", 2.0);
        this->declare_parameter<double>("xy_move", 0.0);
        this->declare_parameter<double>("f_z", 0.0);
        this->declare_parameter<double>("z_nom_alt", -10.0);
        this->declare_parameter<double>("T_psi", 10.0);
        this->declare_parameter<double>("psi_max_angle", 0.7475);
        this->declare_parameter<double>("T_yaw", 5.0);
        this->declare_parameter<bool>("yaw_enable", false);
        this->declare_parameter<double>("dt", 0.01);
        this->declare_parameter<double>("t_z", 10.0);

        auto radio_param = this->get_parameter("circulo.Radio").as_double();
        auto periodo_param = this->get_parameter("Periodo").as_double();
        t_r = this->get_parameter("t_r").as_double();
        T_psi = this->get_parameter("T_psi").as_double();
        psi_max_angle = this->get_parameter("psi_max_angle").as_double();
        T_yaw = std::max(0.0, this->get_parameter("T_yaw").as_double());
        yaw_enable = this->get_parameter("yaw_enable").as_bool();
        z_nom_alt = this->get_parameter("z_nom_alt").as_double();
        dt = this->get_parameter("dt").as_double();
        t_z = this->get_parameter("t_z").as_double();
        f_z = this->get_parameter("f_z").as_double();
        xy_move = this->get_parameter("xy_move").as_double();
        R = radio_param;
        a_z = this->get_parameter("a_z").as_double();

        T = periodo_param;

        RCLCPP_INFO(this->get_logger(), "R:%.2f  t_r: %.2f T: %.2f T_yaw: %.2f yaw_enable: %s",
                    R, t_r, T, T_yaw, yaw_enable ? "true" : "false");

        trajectory_setpoint_ =
            this->create_publisher<ExtendedTrajectorySetpoint>(
                "desired_position",
                1);

        trajectory_setpoint_timer =
            this->create_wall_timer(
                10ms,
                std::bind(&TrajectorySp::trajectory_setpoint_callback, this));

        auto px4_qos = rclcpp::QoS(rclcpp::QoSInitialization(RMW_QOS_POLICY_HISTORY_KEEP_LAST, 1));
        px4_qos.best_effort();
        px4_qos.transient_local();

        vehicle_local_pos_ =
            this->create_subscription<VehicleLocalPosition>(
                "fmu/out/vehicle_local_position_v1",
                px4_qos,
                std::bind(&TrajectorySp::vehicle_local_position_callback, this, _1));

        // ************************************************* //
        // Callback para parámetros dinámicos

        param_callback_handle_ = this->add_on_set_parameters_callback(std::bind(&TrajectorySp::parameters_callback, this, std::placeholders::_1));
    }

private:
    uint64_t t_i{0};
    uint64_t last_trajectory_time_us{0};
    bool trajectory_time_initialized{false};
    double t{};
    double a{};
    double a_z{};
    double R{};
    double t_r{};
    double T{};
    double f_z{0.0};
    double xy_move{};
    double T_psi;
    double psi_max_angle;
    double T_yaw{5.0};
    bool yaw_enable{false};
    bool yaw_active_{false};
    bool yaw_stopping_{false};
    double t_yaw_start_{0.0};
    double t_yaw_ramp_start_{0.0};
    double a_psi_start_{0.0};
    double last_a_psi_{0.0};
    int8_t trajectory_selector;
    uint64_t t_{};
    double z_nom_alt{};
    const double pi{acos(-1.0)};
    double x_offset{0.0};
    double y_offset{0.0};
    double z_offset{0.0};
    double heading_offset{0.0};
    double dt{0.0};

    double u{0.0};
    double u2{0.0};
    double u3{0.0};

    double w2{0.0};
    double w3{0.0};

    double t1{0.0};
    double t2{0.0};

    double arg1{0.0};
    double arg2{0.0};

    double w2_z{0.0};
    double w3_z{0.0};

    double omega_psi{0.0};
    double t_z{0.0};

    double omega{0.0};
    double theta{0.0};
    double omega_z{0.0};

    double c{0.0};
    double s{0.0};
    double c_z{0.0};
    double s_z{0.0};

    double a_dot{0.0};
    double a_ddot{0.0};
    double a_dddot{0.0};

    bool vlp_flag{true};
    bool offset_initialized{false};

    double t_z_{0.0};
    double t_z_P1{0.0};
    double t_z_P2{0.0};

    bool t_r_flag{false};
    bool t_z_flag{false};

    ExtendedTrajectorySetpoint trajectory_{};

    rclcpp::Subscription<VehicleLocalPosition>::SharedPtr vehicle_local_pos_;
    rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_callback_handle_;

    rcl_interfaces::msg::SetParametersResult parameters_callback(const std::vector<rclcpp::Parameter> &params)
    {
        rcl_interfaces::msg::SetParametersResult result;
        result.successful = true;

        for (const auto &param : params)
        {
            if (param.get_name() == "psi_max_angle")
            {
                psi_max_angle = param.as_double();
                RCLCPP_INFO(this->get_logger(), "psi_max_angle: %.2f", psi_max_angle);
            }
            else if (param.get_name() == "T_psi")
            {
                if (param.get_type() != rclcpp::ParameterType::PARAMETER_DOUBLE || param.as_double() <= 0.0)
                {
                    result.successful = false;
                    result.reason = "Parameter 'T_psi' must be a double > 0.";
                    return result;
                }
                T_psi = param.as_double();
                RCLCPP_INFO(this->get_logger(), "T_psi: %.2f", T_psi);
            }
            else if (param.get_name() == "T_yaw")
            {
                if (param.get_type() != rclcpp::ParameterType::PARAMETER_DOUBLE || param.as_double() < 0.0)
                {
                    result.successful = false;
                    result.reason = "Parameter 'T_yaw' must be a double >= 0.";
                    return result;
                }
                T_yaw = param.as_double();
                RCLCPP_INFO(this->get_logger(), "T_yaw: %.2f", T_yaw);
            }
            else if (param.get_name() == "yaw_enable")
            {
                if (param.get_type() != rclcpp::ParameterType::PARAMETER_BOOL)
                {
                    result.successful = false;
                    result.reason = "Parameter 'yaw_enable' must be a bool.";
                    return result;
                }
                yaw_enable = param.as_bool();
                RCLCPP_INFO(this->get_logger(), "yaw_enable: %s", yaw_enable ? "true" : "false");
            }
            else if (param.get_name() == "z_nom_alt")
            {
                z_nom_alt = param.as_double();
                RCLCPP_INFO(this->get_logger(), "z_nom_alt: %.2f", z_nom_alt);
            }
            else if (param.get_name() == "f_z")
            {
                f_z = param.as_double();
                RCLCPP_INFO(this->get_logger(), "f_z: %.2f", f_z);
            }
            else if (param.get_name() == "xy_move")
            {
                xy_move = param.as_double();
                RCLCPP_INFO(this->get_logger(), "xy_move: %.2f", xy_move);
            }
            else if (param.get_name() == "circulo.Radio")
            {
                R = param.as_double();
                RCLCPP_INFO(this->get_logger(), "R: %.2f", R);
            }
            else if (param.get_name() == "Periodo")
            {
                T = param.as_double();
                RCLCPP_INFO(this->get_logger(), "T: %.2f", T);
            }
            else if (param.get_name() == "t_r")
            {
                if (param.get_type() != rclcpp::ParameterType::PARAMETER_DOUBLE || param.as_double() < 0.0)
                {
                    result.successful = false;
                    result.reason = "Parameter 't_r' must be a double >= 0.";
                    return result;
                }
                t_r = param.as_double();
                RCLCPP_INFO(this->get_logger(), "t_r: %.2f", t_r);
            }
            else if (param.get_name() == "a_z")
            {
                a_z = param.as_double();
                RCLCPP_INFO(this->get_logger(), "a_z: %.2f", a_z);
            }
            else
            {
                RCLCPP_WARN(this->get_logger(), "Parameter %s not recognized.", param.get_name().c_str());
            }
        }
        return result;
    }

    void vehicle_local_position_callback(const VehicleLocalPosition &msg)
    {

        if (msg.xy_valid && msg.z_valid)
        {
            vlp_flag = true;
        }
        else
        {
            vlp_flag = false;
        }

        if (!offset_initialized)
        {
            x_offset = msg.x;
            y_offset = msg.y;
            z_offset = msg.z;
            heading_offset = msg.heading;
            offset_initialized = true;
            RCLCPP_INFO(this->get_logger(), "heading_offset: %.2f", heading_offset);
        }
    }

    void trajectory_setpoint_callback()
    {

        const int64_t now_ns = this->get_clock()->now().nanoseconds();

        // Esperar un tiempo válido.
        if (now_ns <= 0)
        {
            return;
        }

        const uint64_t now_us = static_cast<uint64_t>(now_ns / 1000);

        // Anclar el inicio al primer instante válido recibido.
        if (!trajectory_time_initialized && vlp_flag)
        {
            t_i = now_us;
            last_trajectory_time_us = now_us;
            trajectory_time_initialized = true;

            RCLCPP_INFO(
                this->get_logger(),
                "Inicio temporal de trayectoria establecido.");
        }
        else
        {
            // No publicar repetidamente si el reloj no ha avanzado.
            if (now_us == last_trajectory_time_us)
            {
                return;
            }

            // Detectar reinicio o retroceso del reloj.
            if (now_us < last_trajectory_time_us)
            {
                RCLCPP_ERROR(
                    this->get_logger(),
                    "El reloj retrocedio. Reinicia los nodos de control"
                    " y trayectoria antes de continuar.");

                return;
            }

            last_trajectory_time_us = now_us;
        }

        t_ = now_us;
        t = (t_ - t_i) * 1e-6;

        trajectory_.timestamp = t_;
        trajectory_.position[0] = 0.0;
        trajectory_.position[1] = 0.0;
        trajectory_.position[2] = 0.0;
        trajectory_.velocity[0] = 0.0;
        trajectory_.velocity[1] = 0.0;
        trajectory_.velocity[2] = 0.0;
        trajectory_.acceleration[0] = 0.0;
        trajectory_.acceleration[1] = 0.0;
        trajectory_.acceleration[2] = 0.0;
        trajectory_.jerk[0] = 0.0;
        trajectory_.jerk[1] = 0.0;
        trajectory_.jerk[2] = 0.0;
        trajectory_.position_f[0] = 0.0;
        trajectory_.position_f[1] = 0.0;
        trajectory_.heading_rate = 0.0;
        trajectory_.heading = 0.0;

        if (t < t_r)
        {
            if (!t_r_flag)
            {
                RCLCPP_INFO(this->get_logger(), "Esperando %f s para iniciar ...", t_r);
            }

            t_r_flag = true;
        }
        else if (t < (t_r + t_z))
        {
            if (!t_z_flag)
            {
                RCLCPP_INFO(this->get_logger(), "Comezando ascenso ...");
            }
            t_z_flag = true;

            t_z_ = t - t_r;
            t_z_P1 = t_z_ + dt;
            t_z_P2 = t_z_ + 2.0 * dt;
            trajectory_.position[2] = z_nom_alt * (6 * pow(t_z_ / t_z, 5) - 15 * pow(t_z_ / t_z, 4) + 10 * pow(t_z_ / t_z, 3));
            trajectory_.position_f[0] = z_nom_alt * (6 * pow(t_z_P1 / t_z, 5) - 15 * pow(t_z_P1 / t_z, 4) + 10 * pow(t_z_P1 / t_z, 3));
            trajectory_.position_f[1] = z_nom_alt * (6 * pow(t_z_P2 / t_z, 5) - 15 * pow(t_z_P2 / t_z, 4) + 10 * pow(t_z_P2 / t_z, 3));

            if (t >= (t_r + t_z + 2.0 * dt))
            {
                trajectory_.position_f[1] = z_nom_alt;
                trajectory_.position_f[0] = z_nom_alt;
            }
            else if (t >= (t_r + t_z + dt))
            {
                trajectory_.position_f[0] = z_nom_alt;
            }
        }
        else
        {
            trajectory_circle(t - (t_r + t_z), trajectory_);
        }

        trajectory_.position[0] += x_offset;
        trajectory_.position[1] += y_offset;
        trajectory_.position[2] += z_offset;
        trajectory_.position_f[0] += z_offset;
        trajectory_.position_f[1] += z_offset;
        trajectory_.heading += heading_offset;

        trajectory_setpoint_->publish(trajectory_);
    }

    void trajectory_circle(double t, ExtendedTrajectorySetpoint &trajectory__)
    {

        omega = 2.0 * pi / T;
        theta = omega * t;
        omega_z = 2.0 * pi * f_z;

        c = std::cos(theta);
        s = std::sin(theta);
        c_z = std::cos(omega_z * t);
        s_z = std::sin(omega_z * t);

        a = 0.0;
        a_dot = 0.0;
        a_ddot = 0.0;
        a_dddot = 0.0;

        if (t >= 0.0 && t < t_r)
        {
            u = t / t_r;
            u2 = u * u;
            u3 = u2 * u;

            a = R * (3.0 * u2 - 2.0 * u3);
            a_dot = (6.0 * R / t_r) * (u - u2);
            a_ddot = (6.0 * R / (t_r * t_r)) * (1.0 - 2.0 * u);
            a_dddot = -12.0 * R / (t_r * t_r * t_r);
        }
        else if (t >= t_r)
        {
            a = R;
        }

        const double w2 = omega * omega;
        const double w3 = w2 * omega;

        const double t1 = t + dt;
        const double t2 = t + 2.0 * dt;

        const double arg1 = omega_z * t1;
        const double arg2 = omega_z * t2;

        const double w2_z = omega_z * omega_z;
        const double w3_z = w2_z * omega_z;

        omega_psi = (T_psi > 0.0) ? (2.0 * pi / T_psi) : 0.0;

        // Dos muestras futuras de la posición Z
        trajectory_.position_f[0] = z_nom_alt - a_z * std::sin(arg1);
        trajectory_.position_f[1] = z_nom_alt - a_z * std::sin(arg2);

        // Position
        trajectory__.timestamp = t_;

        trajectory__.position[0] = (a * c) * xy_move;
        trajectory__.position[1] = (a * s) * xy_move;
        trajectory__.position[2] = z_nom_alt - a_z * s_z;

        // Velocity
        trajectory__.velocity[0] = (a_dot * c - a * omega * s) * xy_move;
        trajectory__.velocity[1] = (a_dot * s + a * omega * c) * xy_move;
        trajectory__.velocity[2] = -a_z * omega_z * c_z;

        // Acceleration
        trajectory__.acceleration[0] = ((a_ddot - a * w2) * c - 2.0 * a_dot * omega * s) * xy_move;
        trajectory__.acceleration[1] = ((a_ddot - a * w2) * s + 2.0 * a_dot * omega * c) * xy_move;
        trajectory__.acceleration[2] = a_z * w2_z * s_z;

        // Jerk
        trajectory__.jerk[0] = ((a_dddot - 3.0 * a_dot * w2) * c + (a * w3 - 3.0 * a_ddot * omega) * s) * xy_move;
        trajectory__.jerk[1] = ((a_dddot - 3.0 * a_dot * w2) * s + (3.0 * a_ddot * omega - a * w3) * c) * xy_move;
        trajectory__.jerk[2] = a_z * w3_z * c_z;

        compute_yaw_trajectory(t, trajectory__);
    }

    void compute_yaw_trajectory(double t_circle, ExtendedTrajectorySetpoint &trajectory__)
    {
        if (yaw_enable)
        {
            if (!yaw_active_)
            {
                yaw_active_ = true;
                if (!yaw_stopping_)
                {
                    t_yaw_start_ = t_circle;
                    a_psi_start_ = 0.0;
                }
                else
                {
                    a_psi_start_ = last_a_psi_;
                }
                t_yaw_ramp_start_ = t_circle;
                yaw_stopping_ = false;
                RCLCPP_INFO(this->get_logger(),
                            "Iniciando trayectoria de yaw (T_yaw: %.2f s, T_psi: %.2f s, psi_max: %.2f rad).",
                            T_yaw, T_psi, psi_max_angle);
            }

            const double t_yaw = std::max(0.0, t_circle - t_yaw_start_);
            const double t_ramp = std::max(0.0, t_circle - t_yaw_ramp_start_);

            double a_psi = psi_max_angle;
            double a_psi_dot = 0.0;

            if (T_yaw > 0.0 && t_ramp < T_yaw)
            {
                const double u_yaw = t_ramp / T_yaw;
                const double u_yaw2 = u_yaw * u_yaw;
                const double u_yaw3 = u_yaw2 * u_yaw;
                const double u_yaw4 = u_yaw3 * u_yaw;
                const double u_yaw5 = u_yaw4 * u_yaw;

                const double s_yaw = 6.0 * u_yaw5 - 15.0 * u_yaw4 + 10.0 * u_yaw3;
                const double s_yaw_dot = (30.0 * u_yaw4 - 60.0 * u_yaw3 + 30.0 * u_yaw2) / T_yaw;

                a_psi = a_psi_start_ + (psi_max_angle - a_psi_start_) * s_yaw;
                a_psi_dot = (psi_max_angle - a_psi_start_) * s_yaw_dot;
            }

            last_a_psi_ = a_psi;
            const double s_psi = std::sin(omega_psi * t_yaw);
            const double c_psi = std::cos(omega_psi * t_yaw);

            trajectory__.heading = a_psi * s_psi;
            trajectory__.heading_rate = a_psi_dot * s_psi + a_psi * omega_psi * c_psi;
        }
        else
        {
            if (yaw_active_)
            {
                yaw_active_ = false;
                if (T_yaw > 0.0 && std::abs(last_a_psi_) > 0.0)
                {
                    yaw_stopping_ = true;
                    t_yaw_ramp_start_ = t_circle;
                    a_psi_start_ = last_a_psi_;
                }
                else
                {
                    yaw_stopping_ = false;
                    last_a_psi_ = 0.0;
                }
                RCLCPP_INFO(this->get_logger(), "Trayectoria de yaw deshabilitada.");
            }

            if (yaw_stopping_)
            {
                const double t_yaw = std::max(0.0, t_circle - t_yaw_start_);
                const double t_ramp = std::max(0.0, t_circle - t_yaw_ramp_start_);

                if (T_yaw > 0.0 && t_ramp < T_yaw)
                {
                    const double u_yaw = t_ramp / T_yaw;
                    const double u_yaw2 = u_yaw * u_yaw;
                    const double u_yaw3 = u_yaw2 * u_yaw;
                    const double u_yaw4 = u_yaw3 * u_yaw;
                    const double u_yaw5 = u_yaw4 * u_yaw;

                    const double s_yaw = 6.0 * u_yaw5 - 15.0 * u_yaw4 + 10.0 * u_yaw3;
                    const double s_yaw_dot = (30.0 * u_yaw4 - 60.0 * u_yaw3 + 30.0 * u_yaw2) / T_yaw;

                    const double a_psi = a_psi_start_ * (1.0 - s_yaw);
                    const double a_psi_dot = -a_psi_start_ * s_yaw_dot;

                    last_a_psi_ = a_psi;
                    const double s_psi = std::sin(omega_psi * t_yaw);
                    const double c_psi = std::cos(omega_psi * t_yaw);

                    trajectory__.heading = a_psi * s_psi;
                    trajectory__.heading_rate = a_psi_dot * s_psi + a_psi * omega_psi * c_psi;
                }
                else
                {
                    yaw_stopping_ = false;
                    last_a_psi_ = 0.0;
                    trajectory__.heading = 0.0;
                    trajectory__.heading_rate = 0.0;
                }
            }
            else
            {
                trajectory__.heading = 0.0;
                trajectory__.heading_rate = 0.0;
            }
        }
    }

    rclcpp::Publisher<ExtendedTrajectorySetpoint>::SharedPtr trajectory_setpoint_;
    rclcpp::TimerBase::SharedPtr trajectory_setpoint_timer;
};

int main(int argc, char *argv[])
{
    std::cout << "Trajectory node..." << std::endl;
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<TrajectorySp>());
    rclcpp::shutdown();
    return 0;
}
