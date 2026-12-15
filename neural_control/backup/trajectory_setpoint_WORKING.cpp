#include <memory>
#include <chrono>
#include "rclcpp/rclcpp.hpp"
#include <px4_msgs/msg/trajectory_setpoint.hpp>
#include <cmath>
#include <numbers>
#include <control_interfaces/msg/extended_trajectory_setpoint.hpp>

using namespace std::chrono_literals;
using namespace px4_msgs::msg;
using namespace control_interfaces::msg;
using namespace std;

class TrajectorySp : public rclcpp::Node
{
  public:
    TrajectorySp()
    : Node("trajectory_setpoint")
    {
        // ---------------------------- Parámetros ---------------------------------- // 

        this->declare_parameter<double>("circulo.Radio",1.0);
        this->declare_parameter<double>("Periodo", 50.0);
        this->declare_parameter<double>("circulo.Periodo_amplitud", 5.0);
        this->declare_parameter<int>("trajectory_selector", 5.0);
        this->declare_parameter<double>("lemniscata.largo",4.0);
        this->declare_parameter<double>("lemniscata.ancho",3.0);
        

        auto radio_param = this->get_parameter("circulo.Radio").as_double();
        auto periodo_param = this->get_parameter("Periodo").as_double();
        auto trajectory_selector_param = this->get_parameter("trajectory_selector").as_int();
        auto periodo_amplitud_param = this->get_parameter("circulo.Periodo_amplitud").as_double();
        auto lc_largo_param = this->get_parameter("lemniscata.largo").as_double();
        auto lc_ancho_param = this->get_parameter("lemniscata.ancho").as_double();

        R = radio_param;
        t_r = periodo_amplitud_param;
        T = periodo_param;
        lc_largo = lc_largo_param;
        lc_ancho = lc_ancho_param;

        trajectory_selector = static_cast<int>(trajectory_selector_param);

        RCLCPP_INFO(this->get_logger(), "R:%.2f  t_r: %.2f T: %.2f", R, t_r, T);

        trajectory_setpoint_ = this->create_publisher<ExtendedTrajectorySetpoint>("desired_position",10);

        trajectory_setpoint_timer = this->create_wall_timer(1ms,std::bind(&TrajectorySp::trajectory_setpoint_callback,this));
    }
private:
    
    uint64_t t_i{0};
    uint64_t last_trajectory_time_us{0};
    bool trajectory_time_initialized{false};
    double t{};
    double a{};
    double R{};
    double t_r{};
    double T{};
    double lc_ancho{};
    double lc_largo{};
    int8_t trajectory_selector;
    uint64_t t_{};
    const double pi{acos(-1.0)};

    bool trajectory_flag{true};

    ExtendedTrajectorySetpoint trajectory_{};

    void trajectory_setpoint_callback(){

        const int64_t now_ns = this->get_clock()->now().nanoseconds();

            // Esperar un tiempo válido.
            if (now_ns <= 0) {
                return;
            }

            const uint64_t now_us =
                static_cast<uint64_t>(now_ns / 1000);

            // Anclar el inicio al primer instante válido recibido.
            if (!trajectory_time_initialized) {
                t_i = now_us;
                last_trajectory_time_us = now_us;
                trajectory_time_initialized = true;

                RCLCPP_INFO(
                    this->get_logger(),
                    "Inicio temporal de trayectoria establecido.");
            }
            else {
                // No publicar repetidamente si el reloj no ha avanzado.
                if (now_us == last_trajectory_time_us) {
                    return;
                }

                // Detectar reinicio o retroceso del reloj.
                if (now_us < last_trajectory_time_us) {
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
                    
        if (t < t_r){
            trajectory_.timestamp = t_;
            trajectory_.position[0] = 0.0;
            trajectory_.position[1] = 0.0;
            trajectory_.position[2] = -10.0;
            trajectory_.velocity[0] = 0.0;
            trajectory_.velocity[1] = 0.0;
            trajectory_.velocity[2] = 0.0;
            trajectory_.acceleration[0] = 0.0;
            trajectory_.acceleration[1] = 0.0;  
            trajectory_.acceleration[2] = 0.0;
            trajectory_.jerk[0] = 0.0;
            trajectory_.jerk[1] = 0.0;
            trajectory_.jerk[2] = 0.0;
            trajectory_.position_f[0] = -10.0;
            trajectory_.position_f[1] = -10.0;
        }
        else{
            trajectory_circle(t-t_r, trajectory_);
        }
        
        
                
        trajectory_setpoint_->publish(trajectory_);
    }

    void trajectory_circle (float t, ExtendedTrajectorySetpoint &trajectory__){

       
        a = R;

        double omega = 2.0 * pi / T;
        double arg = omega * t; // K
        double arg1 = omega * (t + 0.01); // K + 1 
        double arg2 = omega * (t + 0.02); // K + 2

        // Position
        trajectory__.timestamp = t_;
        trajectory__.position[0] =  0.0;//a * cosf(arg);
        trajectory__.position[1] =  0.0;//a * sinf(arg);
        trajectory__.position[2] = -10.0 + a * sinf64(arg);
        trajectory_.position_f[0] = -10.0 + a * sinf64(arg1);
        trajectory_.position_f[1] = -10.0 + a * sinf64(arg2);

        // Velocity
        trajectory__.velocity[0] = 0.0;//-a * omega * sinf(arg);
        trajectory__.velocity[1] = 0.0;//a * omega * cosf(arg);
        trajectory__.velocity[2] = a * omega * cosf64(arg); //0.0f;

        // Acceleration
        trajectory__.acceleration[0] = 0.0;// -a * omega * omega * cosf(arg);
        trajectory__.acceleration[1] = 0.0;// -a * omega * omega * sinf(arg);
        trajectory__.acceleration[2] =  -a * omega * omega * sinf64(arg); //0.0f;

        // Jerk
        trajectory__.jerk[0] = 0.0;// a * omega * omega * omega * sinf(arg);
        trajectory__.jerk[1] = 0.0;// -a * omega * omega * omega * cosf(arg);
        trajectory__.jerk[2] =  -a * omega * omega * omega * cosf64(arg); // 0.0f;
    }


    rclcpp::Publisher<ExtendedTrajectorySetpoint>::SharedPtr trajectory_setpoint_;
    rclcpp::TimerBase::SharedPtr trajectory_setpoint_timer;


};




int main(int argc, char * argv[])
{
  std::cout << "Trajectory node..." << std::endl;
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<TrajectorySp>());
  rclcpp::shutdown();
  return 0;
}

