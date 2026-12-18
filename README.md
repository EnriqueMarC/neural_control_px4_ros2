# neural_control_px4_ros2

Paquete de control offboard neuronal en **ROS 2 (C++)** para vehículos aéreos multirrotor con **PX4**. Combina un controlador geométrico de actitud basado en cuaterniones con controladores adaptativos neuronales en tiempo real:

- **RHONN** (*Recurrent High-Order Neural Network*) entrenada en línea mediante un Filtro de Kalman Extendido (**EKF**, en forma de Joseph) para el control de altitud (eje $Z$) y guiñada (*Yaw*).
- **RVFL** (*Random Vector Functional Link*) con actualización adaptativa de pesos en línea para la compensación neuronal en el eje vertical ($Z$).

---

## Tabla de contenidos

1. [Arquitectura del sistema](#arquitectura-del-sistema)
2. [Estructura del repositorio](#estructura-del-repositorio)
3. [Requisitos y compilación](#requisitos-y-compilación)
4. [Funcionamiento de los nodos](#funcionamiento-de-los-nodos)
   - [Generador de trayectoria (`trajectory_setpoint_nn`)](#1-generador-de-trayectoria-trajectory_setpoint_nn)
   - [Control de posición RHONN (`position_control_rhonn`)](#2-control-de-posición-rhonn-position_control_rhonn)
   - [Control de posición RVFL (`position_control_rvfl`)](#3-control-de-posición-rvfl-position_control_rvfl)
   - [Control de actitud y Yaw RHONN (`attitude_control`)](#4-control-de-actitud-y-yaw-rhonn-attitude_control)
5. [Launchers (`rhonn` y `rvfl`)](#launchers-rhonn-y-rvfl)
6. [Archivo de configuración YAML (`controller_nn_params.yaml`)](#archivo-de-configuración-yaml-controller_nn_paramsyaml)
7. [Interfaz gráfica de control (`control_gui.py`)](#interfaz-gráfica-de-control-control_guipy)
8. [Comandos para modificar parámetros (en línea y desde YAML)](#comandos-para-modificar-parámetros-en-línea-y-desde-yaml)
9. [Monitoreo y depuración](#monitoreo-y-depuración)
10. [Notas técnicas y consideraciones](#notas-técnicas-y-consideraciones)

---

## Arquitectura del sistema

El esquema de control trabaja en cascada usando la convención de coordenadas **NED** (*North-East-Down*) de PX4:

```mermaid
flowchart LR
    PX4["PX4 Autopilot (uXRCE-DDS)"] -->|"fmu/out/vehicle_local_position_v1"| TRAJ["trajectory_setpoint_nn"]
    PX4 -->|"fmu/out/vehicle_local_position_v1"| POS["position_control_rhonn\nó\nposition_control_rvfl"]
    PX4 -->|"/fmu/out/vehicle_odometry"| ATT["attitude_control"]

    TRAJ -->|"desired_position\n(ExtendedTrajectorySetpoint)"| POS
    POS -->|"desired_direction\n(DesiredDirection)"| ATT
    POS -->|"nn_debug"| DBG1["Debug Posición\n(NeuralNetworkDebugV2 / RVFL)"]

    ATT -->|"fmu/in/vehicle_thrust_setpoint\nfmu/in/vehicle_torque_setpoint\n/fmu/in/offboard_control_mode\n/fmu/in/vehicle_command"| PX4
    ATT -->|"/quaternion_debug\nnn_yaw_debug"| DBG2["Debug Actitud / Yaw"]
```

---

## Estructura del repositorio

```text
.
├── control_interfaces/                     # Mensajes personalizados de ROS 2
│   └── msg/
│       ├── DesiredDirection.msg            # Dirección de empuje deseada, derivada, thrust y yaw
│       ├── ExtendedTrajectorySetpoint.msg  # Posición, velocidad, aceleración, jerk, muestras futuras Z y yaw
│       ├── NeuralNetworkDebugV2.msg        # Telemetría y depuración RHONN (posición Z y yaw)
│       ├── RVFLNeuralNetworkDebug.msg      # Telemetría y depuración RVFL
│       └── QuaternionDebug.msg             # Cuaterniones q, q_d y error q_e
└── neural_control/                         # Paquete principal de control
    ├── config/
    │   └── controller_nn_params.yaml       # Parámetros de todos los nodos
    ├── launch/
    │   ├── rhonn_nn_control.launch.py      # Launcher completo con control de posición RHONN
    │   ├── rvfl_nn_control.launch.py       # Launcher completo con control de posición RVFL
    │   └── trajectory.launch.py            # Launcher individual del nodo de trayectoria
    ├── scripts/
    │   └── control_gui.py                  # Interfaz gráfica PyQt5 para control y perturbaciones en línea
    └── src/
        ├── trajectory_setpoint.cpp         # Ejecutable: trajectory_setpoint_nn
        ├── position_control_rhonn.cpp      # Ejecutable: position_control_rhonn
        ├── position_control_rvfl.cpp       # Ejecutable: position_control_rvfl
        └── attitude_control.cpp            # Ejecutable: attitude_control
```

---

## Requisitos y compilación

### Dependencias
- **ROS 2** (probado con `ament_cmake` y C++17)
- `px4_msgs` (en el workspace)
- `control_interfaces` (incluido en este repositorio)
- `rclcpp`, `std_msgs`, `geometry_msgs`, `Eigen3`
- `rclpy`, `rcl_interfaces` y `PyQt5` (`sudo apt install python3-pyqt5`) para la interfaz gráfica `control_gui.py`
- Agente **Micro XRCE-DDS** y **PX4 SITL / Hardware** comunicando los tópicos `/fmu/out/*` y `/fmu/in/*`

### Compilación

Desde la raíz del workspace (por ejemplo `~/ws_offboard_control`):

```bash
cd ~/ws_offboard_control
colcon build --symlink-install --packages-select control_interfaces neural_control
source install/setup.bash
```

> El flag `--symlink-install` enlaza simbólicamente los archivos de `config/` y `launch/` en `install/share/neural_control/`, permitiendo editar el YAML y volver a lanzar sin recompilar. Si compilas sin `--symlink-install`, vuelve a ejecutar `colcon build --packages-select neural_control` tras modificar el YAML o los launchers.

---

## Funcionamiento de los nodos

### 1. Generador de trayectoria (`trajectory_setpoint_nn`)

Archivo fuente: `neural_control/src/trajectory_setpoint.cpp`  
Ejecutable y nombre de nodo en launchers: `trajectory_setpoint_nn` (por defecto en código: `trajectory_setpoint`).

#### Descripción
Genera referencias suaves en marco **NED** a **100 Hz** (temporizador de `10 ms`) con posición, velocidad, aceleración, *jerk*, dos muestras futuras de altitud (`position_f[0]` en $t + \Delta t$ y `position_f[1]` en $t + 2\Delta t$ para el controlador predictivo RHONN), rumbo (`heading`) y velocidad de rumbo (`heading_rate`).

#### Fases de operación
1. **Inicialización de offset y reloj**:
   - Al recibir el primer mensaje válido (`xy_valid && z_valid`) en `fmu/out/vehicle_local_position_v1`, guarda la posición y orientación iniciales del vehículo (`x_offset`, `y_offset`, `z_offset`, `heading_offset`) para referenciar toda la trayectoria respecto al punto de despegue.
   - Ancla el instante $t = 0$ al primer reloj válido recibido y protege contra saltos hacia atrás del reloj (por ejemplo, al reiniciar simulación).
2. **Fase 1 — Espera inicial ($t < t_r$)**:
   - Mantiene la referencia en el punto inicial (`offset`) durante `t_r` segundos.
3. **Fase 2 — Ascenso suave ($t_r \le t < t_r + t_z$)**:
   - Asciende hasta la altitud nominal `z_nom_alt` (negativa en NED) siguiendo un polinomio quíntico $6u^5 - 15u^4 + 10u^3$ para garantizar continuidad en posición, velocidad y aceleración, calculando también las dos muestras futuras `position_f[0..1]`.
4. **Fase 3 — Trayectoria circular / helicoidal y Yaw ($t \ge t_r + t_z$)**:
   - **Plano XY**: trayectoria circular de radio `circulo.Radio` y periodo `Periodo`, con rampa cúbica suave ($3u^2 - 2u^3$) de duración `t_r`. El factor `xy_move` escala el movimiento horizontal (`0.0` = vuelo estacionario en XY, `1.0` = círculo completo).
   - **Eje Z**: oscilación senoidal alrededor de `z_nom_alt` con amplitud `a_z` y frecuencia `f_z` (Hz):
     $$z_d(t) = z_{\text{nom}} - a_z \sin(2\pi f_z t)$$
   - **Yaw (`heading` y `heading_rate`)**: controlada por `yaw_enable`. Cuando se habilita (`true`), aplica una rampa quíntica de duración `T_yaw` hasta alcanzar amplitud `psi_max_angle` con periodo `T_psi`; al deshabilitar (`false`), desacelera suavemente de vuelta a `0` usando la misma rampa quíntica.

#### Tópicos
| Dirección | Tópico | Tipo |
| :--- | :--- | :--- |
| Suscripción | `fmu/out/vehicle_local_position_v1` | `px4_msgs/msg/VehicleLocalPosition` |
| Publicación | `desired_position` | `control_interfaces/msg/ExtendedTrajectorySetpoint` |

---

### 2. Control de posición RHONN (`position_control_rhonn`)

Archivo fuente: `neural_control/src/position_control_rhonn.cpp`  
Ejecutable / nodo: `position_control_rhonn`

#### Descripción
Calcula el vector unitario de dirección de empuje deseado ($\hat{u}_d$), su derivada temporal ($\dot{\hat{u}}_d$) y la magnitud de empuje normalizada (`t_d`) sincronizado con cada nueva muestra de `fmu/out/vehicle_local_position_v1`.

#### Funcionamiento interno
1. **Control PD + Feedforward de posición (3D)**:
   - Calcula errores $e_p = p - p_d$, $e_v = v - v_d$, $e_a = a - a_d$ y la fuerza virtual:
     $$u_d = K_p e_p + K_v e_v - m g e_z + m a_d, \qquad \dot{u}_d = K_p e_v + K_v e_a + m j_d$$
   - Obtiene el vector unitario $\hat{u}_d = u_d / \|u_d\|$ y su derivada analítica $\dot{\hat{u}}_d$ (con protección numérica si $\|u_d\| < 0.05\, m g$ y límite inferior en $u_{d,z}$).
2. **Identificador y controlador neuronal RHONN + EKF (eje Z)**:
   - Trabaja en altitud positiva ($\chi_1 = -z$, $\chi_2 = -v_z$) filtrada mediante filtros pasa-bajas configurados con `nn.lambda_chi`.
   - Usa funciones de activación $\tanh(0.01\chi_1)$ y $\tanh(0.1\chi_2)$ y actualiza en línea los vectores de pesos $W_1, W_2$ y matrices de covarianza $P_1, P_2$ mediante **EKF en forma de Joseph** (con tasas de aprendizaje `nn.eta`, covarianzas de proceso `nn.Q_1`, `nn.Q_2` y medición `nn.R_1`, `nn.R_2`).
   - Calcula el control neuronal discreto predictivo usando los dos pasos futuros de referencia (`position_f[0]`, `position_f[1]`), ganancias `nn.k_pd`, parámetros de entrada `nn.b_z_1`, `nn.b_z_2` y filtro pasa-bajas en la señal de control (`nn.lambda_U`).
3. **Conmutación suave PD $\leftrightarrow$ RHONN**:
   - Cuando `nn.u_nn_s` cambia a `true`, realiza una mezcla suave durante `T_u` segundos usando un polinomio quíntico $\alpha(t) \in [0, 1]$:
     $$u_{\text{req}} = \alpha\, u_{\text{neural}} + (1 - \alpha)\, \|u_d\|$$
   - Si `nn.u_nn_s` es `false`, regresa inmediatamente a $\alpha = 0$ (control PD puro $\|u_d\|$).
   - Satura el empuje en $[0, \text{max\_thrust}]$ y lo normaliza como `t_d = -u_cmd / max_thrust` (negativo en marco NED).
4. **Escalado dinámico de masa**:
   - El parámetro `mass_scale` (restringido automáticamente a $[0.5, 1.5]$) permite escalar en línea la masa nominal utilizada por el controlador (`m_nom = mass_scale * mass`) para evaluar robustez ante incertidumbre paramétrica.

#### Tópicos
| Dirección | Tópico | Tipo |
| :--- | :--- | :--- |
| Suscripción | `fmu/out/vehicle_local_position_v1` | `px4_msgs/msg/VehicleLocalPosition` |
| Suscripción | `desired_position` | `control_interfaces/msg/ExtendedTrajectorySetpoint` |
| Publicación | `desired_direction` | `control_interfaces/msg/DesiredDirection` |
| Publicación | `nn_debug` | `control_interfaces/msg/NeuralNetworkDebugV2` |

---

### 3. Control de posición RVFL (`position_control_rvfl`)

Archivo fuente: `neural_control/src/position_control_rvfl.cpp`  
Ejecutable / nodo: `position_control_rvfl`

#### Descripción
Alternativa al controlador RHONN para el lazo de posición. Mantiene el mismo controlador PD 3D para la dirección de empuje ($\hat{u}_d$, $\dot{\hat{u}}_d$) y emplea una red neuronal **RVFL** (*Random Vector Functional Link*) para compensar perturbaciones e incertidumbres en el eje vertical ($Z$).

#### Funcionamiento interno
1. **Arquitectura RVFL**:
   - Entradas de red (`nn.n_inputs = 2`): $x_z = [v_z,\; a_r]^T$, donde $a_r = a_{d,z} - \lambda_z e_{v_z}$, escaladas por la matriz diagonal `nn.k_N_vec`.
   - Capa oculta con `nn.n_neurons` neuronas cuyos pesos `D_N` (semilla fija `42`, rango `[-A_dist_limit, A_dist_limit]`) y sesgos `b` (semilla fija `43`, rango `[-b_dist_limit, b_dist_limit]`) permanecen fijos tras el arranque.
   - Activación: $S_i = \tanh(0.5\,\beta\,(D_N \bar{x}_z + b)_i)$ y vector regresor con enlaces directos $\phi_z = [\bar{x}_z^T,\; S^T,\; 1.0]^T$ de dimensión `n_neurons + n_inputs + 1`.
2. **Ley de control y compensación**:
   - Superficie de error filtrado: $s_z = e_{v_z} + \lambda_z e_z$.
   - Empuje base + compensación neuronal:
     $$u_{\text{pd}} = m (g - a_r) + k_s s_z, \qquad u_{\text{nn}} = \hat{\Delta}_z \cdot \text{enable\_compensation}, \qquad u_{\text{rvfl}} = u_{\text{pd}} + u_{\text{nn}}$$
   - Selecciona `u_rvfl` cuando `nn.u_nn_s == true` o `ud_norm` (PD base) cuando `nn.u_nn_s == false`, saturado a $[0, \text{max\_thrust}]$.
3. **Adaptación en línea con anti-windup**:
   - Solo actualiza pesos cuando `u_nn_s == true`, `enable_compensation == true` y el empuje no está saturado (`0 < u_rvfl < max_thrust`):
     $$\hat{W}_z \leftarrow \hat{W}_z + \Delta t \, (\sigma_z \odot \phi_z) \, s_z$$
   - Si la adaptación se desactiva (`u_nn_s == false` o `enable_compensation == false`), reinicia $\hat{W}_z = 0$.

#### Tópicos
| Dirección | Tópico | Tipo |
| :--- | :--- | :--- |
| Suscripción | `fmu/out/vehicle_local_position_v1` | `px4_msgs/msg/VehicleLocalPosition` |
| Suscripción | `desired_position` | `control_interfaces/msg/ExtendedTrajectorySetpoint` |
| Publicación | `desired_direction` | `control_interfaces/msg/DesiredDirection` |
| Publicación | `nn_debug` | `control_interfaces/msg/RVFLNeuralNetworkDebug` |

---

### 4. Control de actitud y Yaw RHONN (`attitude_control`)

Archivo fuente: `neural_control/src/attitude_control.cpp`  
Ejecutable / nodo: `attitude_control`

#### Descripción
Cierra el lazo interno de actitud a la frecuencia de `/fmu/out/vehicle_odometry`, gestiona la entrada a modo **Offboard** y el **armado** en PX4, y envía comandos normalizados de empuje y par (`thrust_and_torque`).

#### Funcionamiento interno
1. **Gestión de modo Offboard y armado (10 Hz)**:
   - Al recibir el primer mensaje en `desired_direction`, comienza a publicar `OffboardControlMode` con `thrust_and_torque = true` cada `100 ms`.
   - Después de 10 mensajes (`1 s`), envía automáticamente `VEHICLE_CMD_DO_SET_MODE` (Offboard: `param1=1.0`, `param2=6.0`) y `VEHICLE_CMD_COMPONENT_ARM_DISARM` (`param1=1.0`).
2. **Verificación de sincronía temporal**:
   - Comprueba el desfase entre `desired_direction.timestamp_sample` y `vehicle_odometry.timestamp_sample`. Si supera `20 ms` (`20000 us`), descarta el cálculo hasta recibir una referencia fresca.
3. **Control geométrico de actitud en cuaterniones (Roll, Pitch y base de Yaw)**:
   - Construye el cuaternión deseado $q_d$ y velocidad angular deseada $\Omega_d$ a partir de $\hat{u}_d$, $\dot{\hat{u}}_d$, $\psi_d$ y $\dot{\psi}_d$.
   - Calcula el error $q_e = q_d^* \otimes q$ evitando el fenómeno de *unwinding* (si $q_{e,w} < 0$, invierte signo de $q_e$) y el error de velocidad angular $\Omega_e = \Omega - R(q_e)^T \Omega_d$.
   - Ley de control con compensación de Coriolis:
     $$\tau_{\text{control}} = J (K_q q_{e,v} + K_o \Omega_e) + \Omega \times (J \Omega)$$
4. **Control neuronal RHONN + EKF para el eje Yaw ($\tau_z$)**:
   - Realiza *unwrapping* continuo de $\psi$ y $\psi_d$ para evitar discontinuidades en $\pm\pi$, filtra los estados con `nn.lambda_chi`, actualiza pesos con EKF (forma de Joseph) cuando `nn.freeze_weights == false`, y calcula $\tau_{\text{nn,yaw}} = J_{zz} U_\psi + (\Omega \times J\Omega)_z$.
   - Permite transición quíntica suave (`T_u`) entre $\tau_{\text{pd,yaw}}$ y $\tau_{\text{nn,yaw}}$ mediante `nn.u_nn_s`.
5. **Escalado dinámico de inercia en Yaw ($\psi$)**:
   - El parámetro `inertia_psi_scale` (restringido automáticamente a $[0.4, 2.5]$) permite escalar en línea el momento de inercia nominal en Yaw utilizado por la ley de control ($J_{zz} = \text{inertia\_psi\_scale} \cdot I_{zz,\text{nom}}$) para evaluar robustez ante perturbaciones virtuales e incertidumbre paramétrica.
6. **Normalización y publicación**:
   - Divide cada componente de $\tau_{\text{control}}$ entre `max_torque` y satura en $[-1, 1]$ antes de publicar en `fmu/in/vehicle_torque_setpoint` junto con el empuje en `fmu/in/vehicle_thrust_setpoint`.

#### Tópicos
| Dirección | Tópico | Tipo |
| :--- | :--- | :--- |
| Suscripción | `desired_direction` | `control_interfaces/msg/DesiredDirection` |
| Suscripción | `/fmu/out/vehicle_odometry` | `px4_msgs/msg/VehicleOdometry` |
| Publicación | `fmu/in/vehicle_torque_setpoint` | `px4_msgs/msg/VehicleTorqueSetpoint` |
| Publicación | `fmu/in/vehicle_thrust_setpoint` | `px4_msgs/msg/VehicleThrustSetpoint` |
| Publicación | `/fmu/in/offboard_control_mode` | `px4_msgs/msg/OffboardControlMode` |
| Publicación | `/fmu/in/vehicle_command` | `px4_msgs/msg/VehicleCommand` |
| Publicación | `/quaternion_debug` | `control_interfaces/msg/QuaternionDebug` |
| Publicación | `nn_yaw_debug` | `control_interfaces/msg/NeuralNetworkDebugV2` |

---

## Launchers (`rhonn` y `rvfl`)

Todos los launchers resuelven de forma portable el archivo `config/controller_nn_params.yaml` mediante `get_package_share_directory('neural_control')` (sin rutas absolutas del workspace), activan `use_sim_time: True` y, en el caso de los launchers de control completo, asignan prioridades de tiempo real (**Round-Robin**, `chrt -r`) y afinidad de núcleo de CPU (`taskset -c`) a cada nodo.

### 1. Launcher RHONN (`rhonn_nn_control.launch.py`)

Comando de ejecución:
```bash
ros2 launch neural_control rhonn_nn_control.launch.py
```

Nodos lanzados:
| Nodo | Ejecutable | Prioridad RT (`chrt -r`) | Núcleo CPU (`taskset -c`) |
| :--- | :--- | :---: | :---: |
| `attitude_control` | `attitude_control` | `45` | `2` |
| `position_control_rhonn` | `position_control_rhonn` | `40` | `3` |
| `trajectory_setpoint_nn` | `trajectory_setpoint_nn` | `5` | `2` |

### 2. Launcher RVFL (`rvfl_nn_control.launch.py`)

Comando de ejecución:
```bash
ros2 launch neural_control rvfl_nn_control.launch.py
```

Nodos lanzados:
| Nodo | Ejecutable | Prioridad RT (`chrt -r`) | Núcleo CPU (`taskset -c`) | Extra |
| :--- | :--- | :---: | :---: | :--- |
| `attitude_control` | `attitude_control` | `45` | `2` | — |
| `position_control_rvfl` | `position_control_rvfl` | `40` | `2` | `emulate_tty=True` |
| `trajectory_setpoint_nn` | `trajectory_setpoint_nn` | `5` | `2` | — |

### 3. Launcher individual de trayectoria (`trajectory.launch.py`)

Útil para pruebas aisladas del generador de trayectorias (sin `chrt`/`taskset`):
```bash
ros2 launch neural_control trajectory.launch.py
```

> **Nota sobre tiempo real (`chrt`) y simulación (`use_sim_time`)**:
> - Para usar `chrt -r` sin `sudo`, tu usuario debe tener permisos de prioridad en tiempo real configurados en `/etc/security/limits.conf` (por ejemplo, `rtprio 99`). Si recibes `Operation not permitted`, configura `limits.conf` o elimina el campo `prefix` del launcher.
> - Si ejecutas en un **dron real** en lugar de simulación (Gazebo/PX4 SITL), cambia `"use_sim_time": True` a `False` en el archivo `.launch.py`.

---

## Archivo de configuración YAML (`controller_nn_params.yaml`)

Ubicación: `neural_control/config/controller_nn_params.yaml`

El archivo agrupa la configuración por nombre de nodo (`/position_control_rhonn`, `/position_control_rvfl`, `/attitude_control`, `/trajectory_setpoint_nn`). Los launchers cargan este archivo desde el directorio `share` del paquete (`get_package_share_directory('neural_control')`), por lo que funciona en cualquier máquina o nombre de workspace. Si compilaste con `colcon build --symlink-install`, los cambios en el YAML se aplican en el siguiente `ros2 launch` sin necesidad de recompilar.

### Parámetros de `/position_control_rhonn`

| Parámetro | Valor en YAML | Tipo | Dinámico en línea | Descripción |
| :--- | :--- | :--- | :---: | :--- |
| `gains_position.kp` | `[14.0, 14.0, 10.0]` | `double[3]` | Sí | Ganancias proporcionales de posición $[k_{px}, k_{py}, k_{pz}]$ (se aplican con signo negativo). |
| `gains_position.kv` | `[2.0, 2.0, 6.0]` | `double[3]` | Sí | Ganancias derivativas de velocidad $[k_{vx}, k_{vy}, k_{vz}]$. |
| `nn.P_1` | `[10.0, 10.0]` | `double[2]` | Sí | Diagonal de la matriz de covarianza inicial $P_1$ (estado $z$). |
| `nn.P_2` | `[10.0, 10.0]` | `double[2]` | Sí | Diagonal de la matriz de covarianza inicial $P_2$ (estado $v_z$). |
| `nn.Q_1` | `[5.0e-5, 5.0e-5]` | `double[2]` | Sí | Diagonal de covarianza de ruido de proceso $Q_1$. |
| `nn.Q_2` | `[1.0e-7, 1.0e-7]` | `double[2]` | Sí | Diagonal de covarianza de ruido de proceso $Q_2$. |
| `nn.R_1` | `1.0e-4` | `double` | Sí | Varianza de ruido de medición $R_1$ del EKF (capa 1). |
| `nn.R_2` | `1.0e-4` | `double` | Sí | Varianza de ruido de medición $R_2$ del EKF (capa 2). |
| `nn.eta` | `[0.06, 0.05]` | `double[2]` | Sí | Tasas de aprendizaje $[\eta_1, \eta_2]$ del EKF. |
| `nn.k_pd` | `[50.0, 10.0]` | `double[2]` | Sí | Ganancias PD de la dinámica de error deseada del controlador neuronal. |
| `nn.b_z_1` | `0.01` | `double` | Sí | Peso fijo de entrada de la ecuación 1 de la RHONN. |
| `nn.b_z_2` | `0.01` | `double` | Sí | Peso fijo de entrada de control de la ecuación 2 de la RHONN. |
| `nn.dt` | `0.01` | `double` | Sí | Paso de tiempo discreto (s) usado en la ley de control RHONN. |
| `nn.lambda_chi` | `[0.65, 0.65]` | `double[2]` | Sí | Coeficientes de filtro pasa-bajas para altitud $\chi_1$ y velocidad $\chi_2$. |
| `nn.lambda_U` | `0.3` | `double` | No (arranque) | Coeficiente de filtro pasa-bajas para la acción de control neuronal $U_z$. |
| `nn.u_nn_s` | `true` | `bool` | Sí | `true`: activa el empuje neuronal RHONN (con transición suave `T_u`). `false`: usa empuje PD. |
| `nn.freeze_weights` | `false` | `bool` | Sí | `true`: congela la actualización EKF de pesos sinápticos ($W_1, W_2$) y covarianzas ($P_1, P_2$). |
| `T_u` | `5.0` | `double` | Sí | Duración (s) de la rampa quíntica de transición PD $\to$ RHONN. |
| `mass_scale` | `1.0` | `double` | Sí | Factor multiplicador de masa nominal (limitado a `[0.5, 1.5]`) para pruebas de incertidumbre. |
| `mass` | `2.0` | `double` | Sí | Masa nominal del vehículo (kg). |
| `gravity` | `9.81` | `double` | Sí | Aceleración de la gravedad ($m/s^2$). |
| `max_thrust` | `41.7906` | `double` | Sí | Empuje máximo total del vehículo (N) para saturación y normalización. |

### Parámetros de `/position_control_rvfl`

| Parámetro | Valor en YAML | Tipo | Dinámico en línea | Descripción |
| :--- | :--- | :--- | :---: | :--- |
| `gains_position.kp` | `[14.0, 14.0, 10.0]` | `double[3]` | Sí | Ganancias proporcionales de posición $[k_{px}, k_{py}, k_{pz}]$. |
| `gains_position.kv` | `[2.0, 2.0, 6.0]` | `double[3]` | Sí | Ganancias derivativas de velocidad $[k_{vx}, k_{vy}, k_{vz}]$. |
| `nn.n_neurons` | `10` | `int` | No (rechazado) | Número de neuronas ocultas de la RVFL (requiere reiniciar el nodo; máx. recomendado `17` con enlaces directos). |
| `nn.n_inputs` | `2` | `int` | No (rechazado) | Dimensión del vector de entrada $x_z = [v_z, a_r]^T$ (requiere reiniciar el nodo). |
| `nn.A_dist_limit` | `1.0` | `double` | No (arranque) | Límite $\pm A$ de distribución uniforme para pesos ocultos fijos $D_N$. |
| `nn.b_dist_limit` | `0.1` | `double` | No (arranque) | Límite $\pm b$ de distribución uniforme para sesgos ocultos fijos $b$. |
| `nn.k_N_vec` | `[0.25, 0.25]` | `double[2]` | Sí | Factores de normalización de las entradas $[v_z, a_r]$. |
| `nn.beta` | `2.0` | `double` | Sí | Pendiente de la función de activación $\tanh(0.5\,\beta\,\cdot)$. |
| `nn.lambda_z` | `2.5` | `double` | Sí | Pendiente $\lambda_z$ de la superficie de error filtrado $s_z = e_{v_z} + \lambda_z e_z$. |
| `nn.k_s` | `4.0` | `double` | Sí | Ganancia proporcional sobre la superficie de error $s_z$. |
| `nn.sigma_z` | `1.2` | `double` | Sí | Tasa de aprendizaje $\sigma_z$ para la actualización de pesos $\hat{W}_z$. |
| `nn.dt` | `0.005` | `double` | Sí | Paso de integración (s) de la ley de adaptación de pesos. |
| `nn.u_nn_s` | `false` | `bool` | Sí | `true`: selecciona el controlador RVFL (`u_rvfl`) con rampa suave `T_u`. `false`: usa empuje PD (`ud_norm`). |
| `nn.enable_compensation` | `false` | `bool` | Sí | Habilita la compensación neuronal (`true` = activa y adapta pesos; `false` = solo `u_pd` y reinicia pesos). |
| `T_u` | `5.0` | `double` | Sí | Duración (s) de la rampa quíntica de transición PD $\to$ RVFL. |
| `mass` | `2.0` | `double` | Sí | Masa nominal del vehículo (kg). |
| `gravity` | `9.81` | `double` | Sí | Gravedad ($m/s^2$). |
| `max_thrust` | `41.7906` | `double` | Sí | Empuje máximo total del vehículo (N). |

### Parámetros de `/attitude_control`

Todos los parámetros de este nodo soportan actualización dinámica con validación estricta de tipo, tamaño y rango.

| Parámetro | Valor en YAML | Tipo | Dinámico en línea | Descripción |
| :--- | :--- | :--- | :---: | :--- |
| `gains_attitude.kq` | `[200.0, 200.0, 100.0]` | `double[3]` | Sí | Ganancias proporcionales de error de cuaternión $[k_{qx}, k_{qy}, k_{qz}]$. |
| `gains_attitude.ko` | `[10.0, 10.0, 5.0]` | `double[3]` | Sí | Ganancias derivativas de velocidad angular $[k_{\omega x}, k_{\omega y}, k_{\omega z}]$. |
| `max_torque` | `[3.8656, 3.3477, 1.2537]` | `double[3]` | Sí (`> 0`) | Pares máximos del vehículo (N·m) en `[roll, pitch, yaw]` para normalización. |
| `inertia` | `[0.0216666667, 0.0216666667, 0.04]` | `double[3]` | Sí (`> 0`) | Diagonal de la matriz de inercia $J = \text{diag}(I_{xx}, I_{yy}, I_{zz})$ ($kg\cdot m^2$). |
| `inertia_psi_scale` | `1.0` | `double` | Sí | Factor multiplicador de inercia nominal en Yaw $I_{zz}$ (limitado automáticamente a `[0.4, 2.5]`) para pruebas de perturbaciones virtuales. |
| `nn.P_1` / `nn.P_2` | `[10.0, 10.0]` | `double[2]` | Sí (`>= 0`) | Diagonales de covarianza inicial del EKF para Yaw ($\psi$ y $\omega_z$). |
| `nn.Q_1` / `nn.Q_2` | `[2.5e-5, 2.5e-5]` / `[5.0e-6, 5.0e-6]` | `double[2]` | Sí (`>= 0`) | Diagonales de covarianza de proceso $Q_1, Q_2$ para Yaw. |
| `nn.R_1` / `nn.R_2` | `2.5e-4` / `5.0e-4` | `double` | Sí (`> 0`) | Varianzas de medición $R_1, R_2$ del EKF para Yaw. |
| `nn.eta` | `[0.08, 0.07]` | `double[2]` | Sí (`>= 0`) | Tasas de aprendizaje del EKF para Yaw. |
| `nn.k_pd` | `[180.0, 15.0]` | `double[2]` | Sí | Ganancias PD de la dinámica de error deseada del controlador RHONN de Yaw. |
| `nn.b_psi_1` / `nn.b_psi_2` | `0.005` / `0.005` | `double` | Sí (`!= 0`) | Pesos fijos de entrada de la RHONN en Yaw. |
| `nn.dt` | `0.005` | `double` | Sí (`> 0`) | Paso de tiempo discreto (s) de la RHONN en Yaw. |
| `nn.lambda_chi` | `[0.65, 0.65]` | `double[2]` | Sí (`[0, 1)`) | Filtro pasa-bajas para $\psi$ y $\omega_z$. |
| `nn.u_nn_s` | `false` | `bool` | Sí | `true`: activa RHONN en Yaw (rampa de `T_u` s). `false`: usa control PD geométrico en Yaw. |
| `nn.freeze_weights` | `false` | `bool` | Sí | `true`: congela los pesos sinápticos $W_1, W_2$ y covarianzas del EKF de Yaw. |
| `T_u` | `5.0` | `double` | Sí (`>= 0`) | Duración (s) de la transición suave PD $\to$ RHONN en Yaw. |

### Parámetros de `/trajectory_setpoint_nn`

| Parámetro | Valor en YAML | Tipo | Dinámico en línea | Descripción |
| :--- | :--- | :--- | :---: | :--- |
| `circulo.Radio` | `1.0` | `double` | Sí | Radio $R$ de la trayectoria circular en el plano XY (m). |
| `Periodo` | `15.0` | `double` | Sí | Periodo $T$ de una vuelta completa del círculo XY (s). |
| `xy_move` | `0.0` | `double` | Sí | Factor de activación/escala en XY (`0.0` = estacionario, `1.0` = círculo completo). |
| `z_nom_alt` | `-5.0` | `double` | Sí | Altitud nominal deseada en marco NED (m; negativo = hacia arriba). |
| `a_z` | `1.0` | `double` | Sí | Amplitud de la oscilación senoidal en Z (m). |
| `f_z` | `0.2` | `double` | Sí | Frecuencia de la oscilación senoidal en Z (Hz). |
| `t_r` | `5.0` | `double` | Sí (`>= 0`) | Tiempo de espera inicial y duración de rampa del radio XY (s). |
| `t_z` | `10.0` | `double` | No (arranque) | Duración de la fase de ascenso suave hasta `z_nom_alt` (s). |
| `yaw_enable` | `false` | `bool` | Sí | Habilita (`true`) o deshabilita (`false`) la trayectoria senoidal de Yaw con rampa suave. |
| `psi_max_angle` | `0.5` | `double` | Sí | Amplitud máxima del ángulo de Yaw (rad). |
| `T_psi` | `5.0` | `double` | Sí (`> 0`) | Periodo de la oscilación senoidal de Yaw (s). |
| `T_yaw` | `5.0` | `double` | Sí (`>= 0`) | Duración de la rampa quíntica de entrada/salida del Yaw (s). |
| `dt` | `0.01` | `double` | No (arranque) | Paso de predicción (s) para las muestras futuras `position_f`. |

---

## Interfaz gráfica de control (`control_gui.py`)

Archivo fuente: `neural_control/scripts/control_gui.py`  
Nodo ROS 2 creado al iniciar: `/neural_control_gui`

La interfaz gráfica (desarrollada en **PyQt5** + `rclpy`) permite operar y supervisar los experimentos en tiempo real mediante clientes asíncronos de servicios de parámetros (`get_parameters` y `set_parameters`), evitando escribir comandos `ros2 param set` manualmente durante el vuelo.

### Requisitos y ejecución

Asegúrate de tener `PyQt5` instalado en el sistema (`sudo apt install python3-pyqt5`) y el workspace compilado y cargado en tu terminal. Puedes abrir la interfaz antes o después de lanzar los nodos de control:

```bash
# Opción 1: ejecutar como nodo instalado del paquete ROS 2 (recomendado)
source ~/ws_offboard_control/install/setup.bash
ros2 run neural_control control_gui.py

# Opción 2: ejecución directa del script desde la raíz del workspace
cd ~/ws_offboard_control
./src/neural_control/scripts/control_gui.py
```

### Descripción y uso de los paneles

La ventana se divide en cinco secciones principales:

#### 1. Barra superior de estado y sincronización
- **Indicadores de conexión en vivo**: consulta cada `1 s` el grafo de ROS 2 y muestra en verde (**activo**) o rojo (**desconectado**) el estado de los tres nodos del esquema:
  - **Posición**: detecta automáticamente si está corriendo `/position_control_rhonn` o `/position_control_rvfl`.
  - **Actitud**: `/attitude_control`.
  - **Trayectoria**: `/trajectory_setpoint_nn` (o `/trajectory_setpoint`).
- **Selector `Nodo Z:`**: permite elegir manualmente a qué controlador de altura apuntar (`/position_control_rhonn` o `/position_control_rvfl`). Si solo uno de los dos está en ejecución, la GUI lo selecciona automáticamente.
- **Sincronización automática y botón `Sincronizar estado`**: en cuanto un nodo aparece activo, la interfaz lee sus parámetros actuales (incluyendo la masa base `mass` y la inercia `inertia[2]`) para reflejar el estado real en pantalla. Si modificas algún parámetro externamente por terminal, pulsa **`Sincronizar estado`** para refrescar todos los controles.

#### 2. Panel 1 — Conmutación de Ley de Control (`Base PD ↔ Neuronal`)
Permite alternar en vuelo entre el controlador nominal y el neuronal tanto en altura como en guiñada:
- **Control de Altura ($Z$)**:
  - Usa el *switch* deslizante o los botones **`Base PD`** / **`Neuronal`** para cambiar entre **`MODO: BASE (PD)`** y **`MODO: NEURONAL`**.
  - Con `/position_control_rhonn`: actualiza `nn.u_nn_s` (`true` inicia la rampa quíntica `T_u` hacia RHONN; `false` vuelve a PD).
  - Con `/position_control_rvfl`: actualiza simultáneamente `nn.u_nn_s` y `nn.enable_compensation`.
  - **Casilla `Congelar pesos EKF`**: activa o desactiva `nn.freeze_weights` en `/position_control_rhonn` para pausar o reanudar el aprendizaje en línea del EKF (se deshabilita automáticamente cuando el nodo seleccionado es RVFL).
- **Control de Actitud en Yaw ($\psi$)**:
  - Conmuta `/attitude_control` (`nn.u_nn_s`) entre **`MODO: BASE (PD)`** y **`MODO: NEURONAL`** mediante su *switch* o los botones **`Base PD`** / **`Neuronal`**.
  - **Casilla `Congelar pesos EKF`**: controla `nn.freeze_weights` en `/attitude_control` para congelar o reactivar la adaptación de pesos del EKF en Yaw.
- Si un nodo no está disponible o rechaza el cambio, el control visual vuelve automáticamente a su estado previo y muestra una alerta en el registro inferior.

#### 3. Panel 2 — Perturbaciones Virtuales en Ley de Control (Masa e Inercia en $\psi$)
Permite inyectar incertidumbre paramétrica controlada en la ley de control para evaluar robustez y adaptación:
- **Escala de Masa (`mass_scale`, rango `[0.50 – 1.50]`)**:
  - Mueve el *slider* o ajusta el selector numérico (`spinbox`, pasos de `0.05×`); la etiqueta superior derecha muestra en todo momento la masa nominal efectiva en unidades físicas: `m_nom = mass × mass_scale` (por ejemplo, `m_nom = 2.500 kg (125%)`).
  - Pulsa **`Aplicar Masa`** para enviar el valor configurado al nodo de posición (`mass_scale` en RHONN, o `mass` escalada en RVFL).
  - **Botón `Nominal (1.0)` y `Escalones rápidos` (`0.50×`, `0.75×`, `1.00×`, `1.25×`, `1.50×`)**: aplican y envían el escalón inmediatamente con un solo clic, sin necesidad de pulsar `Aplicar Masa`.
- **Escala de Inercia en $\psi$ (`inertia_psi_scale`, rango `[0.40 – 2.50]`)**:
  - Ajusta el *slider* o *spinbox* observando el momento de inercia efectivo `J_zz = I_zz × inertia_psi_scale` en `kg·m²` y porcentaje (por ejemplo, `J_zz = 0.06000 kg·m² (150%)`).
  - Pulsa **`Aplicar Inercia ψ`** para enviar `inertia_psi_scale` a `/attitude_control`.
  - **Botón `Nominal (1.0)` y `Escalones rápidos` (`0.40×`, `0.65×`, `1.00×`, `1.50×`, `2.00×`, `2.50×`)**: envían el cambio instantáneamente con un clic.

#### 4. Panel 3 — Trayectoria Senoidal en Yaw ($\psi_d$)
Gestiona la referencia de guiñada generada por `/trajectory_setpoint_nn`:
- **Ajuste de parámetros**:
  - **Amplitud máx. (`psi_max_angle`)**: rango `[0.000, π] rad`, mostrando debajo su conversión automática a grados (`≈ 28.6°`).
  - **Periodo senoidal (`T_psi`)**: rango `[0.50, 120.00] s`, mostrando debajo la frecuencia equivalente (`f = 0.200 Hz`).
  - **Tiempo de rampa suave (`T_yaw`)**: rango `[0.00, 60.00] s`, duración de la transición quíntica de entrada y salida.
  - Pulsa **`Enviar Parámetros de Yaw`** para actualizar estos tres parámetros en caliente (incluso mientras la trayectoria está activa).
- **Inicio y detención suave**:
  - **Botón verde `Iniciar Trayectoria Yaw` (o activar el *switch*)**: envía conjuntamente `psi_max_angle`, `T_psi`, `T_yaw` y `yaw_enable = true`, cambiando el estado a **`ACTIVA`**.
  - **Botón rojo `Detener Yaw (Rampa a 0)` (o apagar el *switch*)**: envía `yaw_enable = false` para desacelerar suavemente la referencia de Yaw hasta `0 rad` durante `T_yaw` segundos, pasando el estado a **`DETENIDA`**.

#### 5. Registro de comandos ROS 2 (bitácora inferior)
Muestra en orden cronológico (`[HH:MM:SS]`) todas las peticiones enviadas por la GUI con etiqueta `[OK  ]` cuando el nodo confirma el cambio (por ejemplo, `/position_control_rhonn -> mass_scale=1.25`) o `[WARN]` si el servicio no está disponible o un valor fue rechazado. Incluye el botón **`Limpiar`** para vaciar el historial entre pruebas.

### Flujo de uso recomendado durante un experimento

1. Inicia PX4 (SITL o hardware) junto con el agente Micro XRCE-DDS y lanza el esquema de control deseado (`rhonn_nn_control.launch.py` o `rvfl_nn_control.launch.py`).
2. Ejecuta `ros2 run neural_control control_gui.py` y verifica en la barra superior que **Posición**, **Actitud** y **Trayectoria** aparezcan en verde (**activo**).
3. Espera a que el dron complete el ascenso inicial hasta la altitud nominal (`z_nom_alt`).
4. Si evaluarás guiñada, configura amplitud/periodo en el **Panel 3** y pulsa **`Iniciar Trayectoria Yaw`**.
5. En el **Panel 1**, alterna entre **`Base PD`** y **`Neuronal`** en Altura ($Z$) y/o Yaw ($\psi$), y utiliza los **Escalones rápidos** del **Panel 2** para inyectar cambios de masa o inercia y comparar la respuesta transitoria (opcionalmente marcando **`Congelar pesos EKF`** para evaluar el desempeño con pesos fijos).

---

## Comandos para modificar parámetros (en línea y desde YAML)

### A. Modificación desde el archivo YAML

1. **Edición directa antes de lanzar**:
   Edita `neural_control/config/controller_nn_params.yaml` y vuelve a lanzar el sistema (si no usaste `--symlink-install`, recompila primero con `colcon build --packages-select neural_control`):
   ```bash
   nano src/neural_control/config/controller_nn_params.yaml
   ros2 launch neural_control rhonn_nn_control.launch.py
   ```

2. **Recargar un archivo YAML en un nodo ya en ejecución**:
   Aplica todos los parámetros dinámicos definidos para un nodo desde el YAML instalado sin detener el vuelo:
   ```bash
   YAML_PATH=$(ros2 pkg prefix neural_control)/share/neural_control/config/controller_nn_params.yaml
   ros2 param load /position_control_rhonn "$YAML_PATH"
   ros2 param load /position_control_rvfl "$YAML_PATH"
   ros2 param load /attitude_control "$YAML_PATH"
   ros2 param load /trajectory_setpoint_nn "$YAML_PATH"
   ```

3. **Guardar (exportar) los parámetros ajustados en línea a un YAML**:
   ```bash
   ros2 param dump /position_control_rhonn > rhonn_tuned.yaml
   ros2 param dump /attitude_control > attitude_tuned.yaml
   ```

---

### B. Modificación en línea con `ros2 param`

#### Comandos generales de inspección
```bash
# Listar todos los parámetros de un nodo
ros2 param list /position_control_rhonn

# Consultar el valor actual de un parámetro
ros2 param get /position_control_rhonn nn.u_nn_s
ros2 param get /attitude_control gains_attitude.kq
```

#### 1. Comandos para `/trajectory_setpoint_nn`
```bash
# Activar o desactivar el movimiento circular en XY (0.0 = hover, 1.0 = círculo)
ros2 param set /trajectory_setpoint_nn xy_move 1.0
ros2 param set /trajectory_setpoint_nn xy_move 0.0

# Cambiar radio (m), periodo (s) y tiempo de rampa (s) del círculo
ros2 param set /trajectory_setpoint_nn circulo.Radio 2.0
ros2 param set /trajectory_setpoint_nn Periodo 20.0
ros2 param set /trajectory_setpoint_nn t_r 5.0

# Cambiar altitud nominal (NED, negativo = subir) y oscilación en Z
ros2 param set /trajectory_setpoint_nn z_nom_alt -6.0
ros2 param set /trajectory_setpoint_nn a_z 1.5
ros2 param set /trajectory_setpoint_nn f_z 0.15

# Habilitar/deshabilitar trayectoria suave de Yaw y sus parámetros
ros2 param set /trajectory_setpoint_nn yaw_enable true
ros2 param set /trajectory_setpoint_nn psi_max_angle 0.75
ros2 param set /trajectory_setpoint_nn T_psi 8.0
ros2 param set /trajectory_setpoint_nn T_yaw 4.0
ros2 param set /trajectory_setpoint_nn yaw_enable false
```

#### 2. Comandos para `/position_control_rhonn`
```bash
# Conmutar entre control PD (false) y control neuronal RHONN (true)
ros2 param set /position_control_rhonn nn.u_nn_s true
ros2 param set /position_control_rhonn nn.u_nn_s false

# Congelar o reanudar la adaptación de pesos del EKF en posición Z
ros2 param set /position_control_rhonn nn.freeze_weights true
ros2 param set /position_control_rhonn nn.freeze_weights false

# Cambiar tiempo de transición suave PD -> RHONN (s)
ros2 param set /position_control_rhonn T_u 3.0

# Inyectar incertidumbre / escalado de masa en línea (rango [0.5, 1.5])
ros2 param set /position_control_rhonn mass_scale 1.25
ros2 param set /position_control_rhonn mass_scale 1.0

# Ajustar ganancias PD de posición
ros2 param set /position_control_rhonn gains_position.kp "[14.0, 14.0, 10.0]"
ros2 param set /position_control_rhonn gains_position.kv "[2.0, 2.0, 6.0]"

# Sintonizar parámetros de la RHONN / EKF en línea
ros2 param set /position_control_rhonn nn.eta "[0.06, 0.05]"
ros2 param set /position_control_rhonn nn.k_pd "[50.0, 10.0]"
ros2 param set /position_control_rhonn nn.lambda_chi "[0.65, 0.65]"
ros2 param set /position_control_rhonn nn.Q_1 "[5.0e-5, 5.0e-5]"
ros2 param set /position_control_rhonn nn.Q_2 "[1.0e-7, 1.0e-7]"
ros2 param set /position_control_rhonn nn.R_1 1.0e-4
ros2 param set /position_control_rhonn nn.R_2 1.0e-4
ros2 param set /position_control_rhonn nn.b_z_1 0.01
ros2 param set /position_control_rhonn nn.b_z_2 0.01
```

#### 3. Comandos para `/position_control_rvfl`
```bash
# Activar o desactivar controlador RVFL (true = RVFL, false = PD base)
ros2 param set /position_control_rvfl nn.u_nn_s true
ros2 param set /position_control_rvfl nn.u_nn_s false

# Activar (true) o desactivar (false) la compensación neuronal y adaptación de pesos
ros2 param set /position_control_rvfl nn.enable_compensation true
ros2 param set /position_control_rvfl nn.enable_compensation false

# Sintonizar parámetros de la RVFL en línea
ros2 param set /position_control_rvfl nn.sigma_z 1.5
ros2 param set /position_control_rvfl nn.k_s 4.5
ros2 param set /position_control_rvfl nn.lambda_z 2.5
ros2 param set /position_control_rvfl nn.beta 2.0
ros2 param set /position_control_rvfl nn.k_N_vec "[0.25, 0.25]"
ros2 param set /position_control_rvfl nn.dt 0.005

# Ajustar ganancias PD de posición y parámetros físicos
ros2 param set /position_control_rvfl gains_position.kp "[14.0, 14.0, 10.0]"
ros2 param set /position_control_rvfl gains_position.kv "[2.0, 2.0, 6.0]"
ros2 param set /position_control_rvfl mass 2.0
```

#### 4. Comandos para `/attitude_control`
```bash
# Ajustar ganancias de actitud (cuaternión y velocidad angular)
ros2 param set /attitude_control gains_attitude.kq "[200.0, 200.0, 100.0]"
ros2 param set /attitude_control gains_attitude.ko "[10.0, 10.0, 5.0]"

# Activar/desactivar control neuronal RHONN en Yaw
ros2 param set /attitude_control nn.u_nn_s true
ros2 param set /attitude_control nn.u_nn_s false

# Congelar o reanudar la adaptación de pesos del EKF en Yaw
ros2 param set /attitude_control nn.freeze_weights true
ros2 param set /attitude_control nn.freeze_weights false

# Sintonizar RHONN de Yaw y transición suave
ros2 param set /attitude_control T_u 5.0
ros2 param set /attitude_control nn.eta "[0.08, 0.07]"
ros2 param set /attitude_control nn.k_pd "[180.0, 15.0]"
ros2 param set /attitude_control nn.lambda_chi "[0.65, 0.65]"
ros2 param set /attitude_control nn.Q_1 "[2.5e-5, 2.5e-5]"
ros2 param set /attitude_control nn.Q_2 "[5.0e-6, 5.0e-6]"
ros2 param set /attitude_control nn.R_1 2.5e-4
ros2 param set /attitude_control nn.R_2 5.0e-4

# Inyectar perturbación virtual / escalado de inercia en Yaw en línea (rango [0.4, 2.5])
ros2 param set /attitude_control inertia_psi_scale 1.5
ros2 param set /attitude_control inertia_psi_scale 1.0

# Modificar parámetros físicos del vehículo
ros2 param set /attitude_control inertia "[0.0216666667, 0.0216666667, 0.04]"
ros2 param set /attitude_control max_torque "[3.8656, 3.3477, 1.2537]"
```

---

## Monitoreo y depuración

Comandos útiles para inspeccionar señales y frecuencias en tiempo real:

```bash
# Verificar frecuencias de los tópicos principales
ros2 topic hz /desired_position
ros2 topic hz /desired_direction
ros2 topic hz /nn_debug
ros2 topic hz /nn_yaw_debug

# Visualizar telemetría de redes neuronales y actitud
ros2 topic echo /nn_debug
ros2 topic echo /nn_yaw_debug
ros2 topic echo /quaternion_debug

# Grabar un rosbag con todos los datos de experimento
ros2 bag record /desired_position /desired_direction /nn_debug /nn_yaw_debug /quaternion_debug /fmu/out/vehicle_local_position_v1 /fmu/out/vehicle_odometry /fmu/in/vehicle_thrust_setpoint /fmu/in/vehicle_torque_setpoint
```

---

## Notas técnicas y consideraciones

1. **Límite de neuronas en `position_control_rvfl`**: los arreglos de depuración `w`, `phi` y `activation_function` en `RVFLNeuralNetworkDebug.msg` tienen longitud fija de `20`. Dado que con enlaces directos `n_variables = n_neurons + n_inputs + 1`, mantén `nn.n_neurons <= 17` si deseas ver todos los pesos en `/nn_debug`. Además, cambiar `nn.n_neurons` o `nn.n_inputs` requiere reiniciar el nodo.
2. **Carga portable del YAML (`get_package_share_directory`)**: los launchers localizan `controller_nn_params.yaml` dentro del directorio instalado del paquete (`share/neural_control/config/`), evitando dependencias de rutas absolutas al clonar en otras computadoras. Compilar con `colcon build --symlink-install` permite editar el archivo directamente en `src/` sin recompilar.
3. **Parámetros que solo se aplican al inicio**: `nn.lambda_U` en `position_control_rhonn`, `nn.n_neurons` / `nn.n_inputs` / `nn.A_dist_limit` / `nn.b_dist_limit` en `position_control_rvfl`, y `t_z` / `dt` en `trajectory_setpoint_nn` se leen únicamente al arrancar el nodo; modifícalos en el YAML antes de lanzar.
