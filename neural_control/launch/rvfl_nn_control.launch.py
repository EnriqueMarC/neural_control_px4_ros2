import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

def generate_launch_description():
    use_sim_time_arg = DeclareLaunchArgument(
        'use_sim_time',
        default_value='true',
        description='Use simulation (/clock) time if true'
    )
    use_sim_time = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)

    config_params = os.path.join(
        get_package_share_directory('neural_control'),
        'config',
        'controller_nn_params.yaml'
    )

    return LaunchDescription([
        use_sim_time_arg,
        Node(
            package='neural_control',
            executable='attitude_control',
            name='attitude_control',
            parameters=[config_params,
                        {"use_sim_time": use_sim_time}],
            prefix='chrt -r 45 taskset -c 2',
            output='screen'
        ),

        Node(
            package='neural_control',
            executable='position_control_rvfl',
            name='position_control_rvfl',
            parameters=[config_params,
                        {"use_sim_time": use_sim_time}],
            prefix='chrt -r 40 taskset -c 3',
            output='screen',
            emulate_tty=True
        ),

        Node(
            package='neural_control',
            executable='trajectory_setpoint_nn',
            name='trajectory_setpoint_nn',
            parameters=[
                config_params,
                {"use_sim_time": use_sim_time}],
            prefix='chrt -r 5 taskset -c 2',
            output='screen'
        )
    ])
