#!/usr/bin/env python3
# coding=utf-8

import time
import rclpy
from rclpy.node import Node
from modularized_bhv_msgs.msg import CurrentStateMsg
from std_msgs.msg import String
from geometry_msgs.msg import Twist
from sensor_msgs.msg import JointState
from edrom_msgs.msg import VisionData

ACTIVE_STATES = ('walking', 'aligning_body', 'aligning_foot')


class WalkingRoutine(Node):
    """
    Nó Gerente da Rotina de Caminhada e Alinhamento.
    Ativado pelos estados 'walking', 'aligning_body' e 'aligning_foot'.
    - Zera todas as velocidades (linear e angular) a cada troca de estado.
    - Comanda o rastreamento da bola pela cabeça.
    - Comanda o corpo para andar, girar para alinhar ou fazer micro-passos.
    """
    def __init__(self):
        super().__init__('walking_routine_node')

        # --- Variáveis de Controle ---
        self.is_active = False
        self.current_fsm_state = ""
        self.stop_until = 0.0  # Mantém velocidade zero brevemente na troca entre estados ativos

        # --- Parâmetros ---
        self.declare_parameter('walk_speed_x', 0.1)
        self.declare_parameter('kp_body_align', 0.8)
        self.declare_parameter('kp_foot_strafe', 0.001)
        self.declare_parameter('kp_foot_forward', 0.001)
        self.declare_parameter('kicking_hotspot_x', 320.0)
        self.declare_parameter('kicking_hotspot_y', 400.0)
        self.declare_parameter('transition_stop_duration', 0.1)  # Tempo (s) segurando zero na troca

        # Obtém os valores dos parâmetros
        self.walk_speed_x = self.get_parameter('walk_speed_x').get_parameter_value().double_value
        self.kp_body_align = self.get_parameter('kp_body_align').get_parameter_value().double_value
        self.kp_foot_strafe = self.get_parameter('kp_foot_strafe').get_parameter_value().double_value
        self.kp_foot_forward = self.get_parameter('kp_foot_forward').get_parameter_value().double_value
        self.kicking_hotspot_x = self.get_parameter('kicking_hotspot_x').get_parameter_value().double_value
        self.kicking_hotspot_y = self.get_parameter('kicking_hotspot_y').get_parameter_value().double_value
        self.transition_stop_duration = (
            self.get_parameter('transition_stop_duration').get_parameter_value().double_value
        )

        # --- Variáveis de Sensores ---
        self.head_pan_angle = 0.0
        self.ball_x = 0.0
        self.ball_y = 0.0

        self.timer_period = 0.05  # 20 Hz

        # --- Subscribers ---
        self.state_sub = self.create_subscription(
            CurrentStateMsg, '/transitions_and_states/state_machine', self.state_callback, 10
        )
        self.head_feedback_sub = self.create_subscription(
            JointState, '/goal_joint_states', self.head_feedback_callback, 10
        )
        self.vision_sub = self.create_subscription(
            VisionData, 'vision2BhvTopic', self.vision_callback, 10
        )

        # --- Publishers ---
        self.head_control_pub = self.create_publisher(String, '/head_control/state', 10)
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        # --- Timer ---
        self.timer = self.create_timer(self.timer_period, self.control_loop)

        self.get_logger().info("Rotina de Caminhada e Alinhamento pronta e ouvindo ordens.")

    def stop_robot(self):
        """Publica Twist com todas as velocidades (linear.x/y/z e angular.x/y/z) zeradas."""
        self.cmd_vel_pub.publish(Twist())

    def state_callback(self, msg: CurrentStateMsg):
        """Detecta troca de estado, zera as velocidades anteriores e ativa/desativa a rotina."""
        new_state = msg.current_state
        if new_state == self.current_fsm_state:
            return

        prev_state = self.current_fsm_state
        was_active = self.is_active
        will_be_active = new_state in ACTIVE_STATES

        self.current_fsm_state = new_state
        self.is_active = will_be_active

        # Zera imediatamente todas as velocidades ao trocar saindo ou entrando em estados ativos
        if was_active or will_be_active:
            self.stop_robot()
            # Na troca direta entre dois estados ativos, segura o zero por transition_stop_duration
            if was_active and will_be_active and self.transition_stop_duration > 0.0:
                self.stop_until = time.monotonic() + self.transition_stop_duration
            else:
                self.stop_until = 0.0

            self.get_logger().info(
                f"Troca de estado '{prev_state}' -> '{new_state}': velocidades zeradas."
            )

    def head_feedback_callback(self, msg: JointState):
        """Armazena o ângulo de pan da cabeça."""
        try:
            index = msg.name.index('head_pan')
            self.head_pan_angle = msg.position[index]
        except (ValueError, IndexError):
            pass

    def vision_callback(self, msg: VisionData):
        """Armazena a posição da bola na imagem."""
        if msg.ball.found:
            self.ball_x = float(msg.ball.x)
            self.ball_y = float(msg.ball.y)

    def control_loop(self):
        """Se a rotina estiver ativa, executa a sub-rotina correspondente."""
        if not self.is_active:
            return

        # Mantém velocidades zeradas durante a janela de transição entre estados ativos
        if time.monotonic() < self.stop_until:
            self.stop_robot()
            return

        # Comanda o especialista da cabeça para ficar em modo de rastreamento
        head_command = String()
        head_command.data = "TRACKING"
        self.head_control_pub.publish(head_command)

        if self.current_fsm_state == 'walking':
            self.execute_walk_forward()
        elif self.current_fsm_state == 'aligning_body':
            self.execute_body_alignment()
        elif self.current_fsm_state == 'aligning_foot':
            self.execute_foot_alignment()
        else:
            self.stop_robot()

    def execute_walk_forward(self):
        """Comanda o robô para andar para frente."""
        twist_command = Twist()
        twist_command.linear.x = self.walk_speed_x
        self.cmd_vel_pub.publish(twist_command)
        self.get_logger().info("Executando: Andar para frente.", throttle_duration_sec=1.0)

    def execute_body_alignment(self):
        """Comanda o robô para girar no eixo até alinhar o corpo com a cabeça."""
        twist_command = Twist()
        twist_command.angular.z = self.kp_body_align * self.head_pan_angle
        self.cmd_vel_pub.publish(twist_command)
        self.get_logger().info(
            f"Executando: Alinhar corpo (Ângulo da cabeça: {self.head_pan_angle:.2f})",
            throttle_duration_sec=1.0,
        )

    def execute_foot_alignment(self):
        """Comanda micro-passos para alinhar o pé com a bola."""
        error_x = self.kicking_hotspot_x - self.ball_x
        error_y = self.kicking_hotspot_y - self.ball_y

        twist_command = Twist()
        twist_command.linear.y = self.kp_foot_strafe * error_x
        twist_command.linear.x = self.kp_foot_forward * error_y

        self.cmd_vel_pub.publish(twist_command)
        self.get_logger().info(
            f"Executando: Alinhar pé (Erro X: {error_x:.1f}, Erro Y: {error_y:.1f})",
            throttle_duration_sec=1.0,
        )


def main(args=None):
    rclpy.init(args=args)
    walking_routine = WalkingRoutine()
    try:
        rclpy.spin(walking_routine)
    except KeyboardInterrupt:
        pass
    finally:
        walking_routine.stop_robot()
        walking_routine.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
