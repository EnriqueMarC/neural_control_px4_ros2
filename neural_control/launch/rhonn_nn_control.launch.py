import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    config_params = os.path.join(
        get_package_share_directory('neural_control'),
        'config',
        'controller_nn_params.yaml'
    )

    return LaunchDescription([
        # Primer nodo (el que ya ejecutas por comando)
        Node(
            package='neural_control',
            executable='attitude_control',
            name='attitude_control',
            parameters=[config_params, 
                        {"use_sim_time": True},
                        ],
            prefix='chrt -r 45 taskset -c 2',
            output='screen'
        ),
        
        # Segundo nodo (reemplaza los valores con los de tu segundo nodo)
        Node(
            package='neural_control', # Cambia si pertenece a otro paquete
            executable='position_control_rhonn', 
            name='position_control_rhonn',
            parameters=[config_params, 
                        {"use_sim_time": True},
                        ], 
        prefix='chrt -r 40 taskset -c 3',
            output='screen'
        ),

        Node(
            package='neural_control',
            executable='trajectory_setpoint_nn',
            name='trajectory_setpoint_nn',
            parameters=[
                config_params,
                {"use_sim_time": True},
            ],
            prefix='chrt -r 5 taskset -c 2',
            output='screen'
        )
    ])
