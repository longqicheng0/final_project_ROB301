
#!/usr/bin/env python3

import numpy as np
import rclpy

from geometry_msgs.msg import TwistStamped
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Float64MultiArray, UInt32

# Calibrated 8-bit RGB references.
RGB_REFERENCES = {
    "orange": (246, 119, 93),
    "green":  (185, 190, 180),
    "yellow": (220, 200, 187),
    "blue":   (170, 170, 170),
    "tape":   (150, 132, 142),
    "floor":  (160, 150, 140)
}

COLOR_THRESHOLD = 50

# Consecutive samples required for control and localization decisions.
STABLE_READINGS = 4
OFFICE_COLOR_STABLE_READINGS = 30

# Pixel setpoint, forward speed (m/s), and steering gain.
LINE_CENTER = 320
LINEAR_SPEED = 0.04
LINE_KP = 0.004

# Timer periods in seconds.
CONTROL_PERIOD = 0.05
STATUS_PERIOD = 1.0

RGB_TOPIC = '/mean_img_rgb'
LINE_TOPIC = '/line_idx'
CMD_TOPIC = '/cmd_vel'

BELIEF_TOPIC = '/office_belief'
ESTIMATE_TOPIC = '/estimated_office'

OFFICES = np.arange(2, 13)

# Practice topology: offices 2 through 12.
# Replace with final map when announced.
TOPOLOGY_COLORS = [
    "yellow", "green", "blue",
    "orange", "orange", "green",
    "blue", "orange", "yellow",
    "green", "blue"
]

MOTION_MODEL = {
    -1: (0.95, 0.02, 0.03),
     0: (0.02, 0.96, 0.02),
     1: (0.03, 0.02, 0.95)
}

# Rows are observed colors; columns follow COLOR_INDEX.
SENSOR_MODEL = {
    "blue":    np.array([0.60, 0.20, 0.05, 0.05]),
    "green":   np.array([0.20, 0.60, 0.05, 0.05]),
    "yellow":  np.array([0.05, 0.05, 0.65, 0.20]),
    "orange":  np.array([0.05, 0.05, 0.15, 0.60]),
    "nothing": np.array([0.10, 0.10, 0.10, 0.10])
}

COLOR_INDEX = {
    "blue": 0,
    "green": 1,
    "yellow": 2,
    "orange": 3
}


class BayesianLocalizer:

    def __init__(self):

        # Start with a uniform prior over all offices.
        n = len(OFFICES)
        self.belief = np.full(n, 1.0 / n)

        # Retain posteriors for diagnostics and plotting.
        self.history = [self.belief.copy()]

    def update(self, observed_color, moved_forward):
        """Apply a measurement update, with prediction after forward travel."""

        if moved_forward:

            reverse, stay, forward = MOTION_MODEL[1]

            previous = self.belief

            # np.roll models the office sequence as circular.
            prediction = (
                forward * np.roll(previous, 1)
                + stay * previous
                + reverse * np.roll(previous, -1)
            )

        else:
            prediction = self.belief.copy()

        likelihood = np.array([
            SENSOR_MODEL[observed_color][COLOR_INDEX[color]]
            for color in TOPOLOGY_COLORS
        ])

        # Bayes filter: posterior is proportional to prediction * likelihood.
        posterior = prediction * likelihood
        total = posterior.sum()

        if total <= 0:
            raise ValueError(
                "Invalid Bayesian normalization"
            )

        self.belief = posterior / total
        self.history.append(self.belief.copy())

        best_index = int(np.argmax(self.belief))

        estimated_office = int(OFFICES[best_index])
        confidence = float(self.belief[best_index])

        return estimated_office, confidence


class FinalProject(Node):

    def __init__(self):
        super().__init__('Final_Project')

        self.line_index = None
        self.rgb_value = None
        self.predicted_color = None

        self.surface = None

        self.candidate_detection = None
        self.confirmed_detection = None
        self.stable_count = 0

        self.ready_for_next_office = False

        self.initial_observation_done = False

        self.localizer = BayesianLocalizer()

        self.estimated_office = None
        self.localization_confidence = None

        self.done = False

        self.create_subscription(
            Float64MultiArray,
            RGB_TOPIC,
            self.rgb_callback,
            10
        )

        self.create_subscription(
            UInt32,
            LINE_TOPIC,
            self.line_callback,
            10
        )

        self.cmd_pub = self.create_publisher(
            TwistStamped,
            CMD_TOPIC,
            10
        )

        self.belief_pub = self.create_publisher(
            Float64MultiArray,
            BELIEF_TOPIC,
            10
        )

        self.estimate_pub = self.create_publisher(
            UInt32,
            ESTIMATE_TOPIC,
            10
        )

        self.control_timer = self.create_timer(
            CONTROL_PERIOD,
            self.control_loop
        )

        self.status_timer = self.create_timer(
            STATUS_PERIOD,
            self.log_status
        )

        self.get_logger().info(
            'Final Project initialized.'
        )

    def line_callback(self, msg):
        self.line_index = msg.data

    def rgb_callback(self, msg):
        if len(msg.data) < 3:
            return

        self.rgb_value = tuple(msg.data[:3])

        detected = self.classify_surface(
            *self.rgb_value
        )

        if self.done:
            return

        observed_color = (
            self.predicted_color.lower()
            if detected == "OFFICE"
            else None
        )

        detection = (detected, observed_color)

        # Commit only consecutive, matching classifications.
        if detection == self.candidate_detection:
            self.stable_count += 1
        else:
            self.candidate_detection = detection
            self.stable_count = 1

        if self.stable_count < STABLE_READINGS:
            return

        if detection != self.confirmed_detection:

            self.confirmed_detection = detection
            self.surface = detected

            self.get_logger().info(
                f'Surface: {detected}, '
                f'color: {observed_color}'
            )

            if detected == "PATH":
                # PATH arms the next PATH -> OFFICE localization update.
                self.ready_for_next_office = True

        if detected != "OFFICE":
            return

        # Localization uses a longer filter than motion control.
        if self.stable_count < OFFICE_COLOR_STABLE_READINGS:
            return

        if not self.initial_observation_done:

            self.handle_initial_observation(
                observed_color
            )

            self.ready_for_next_office = False

        elif self.ready_for_next_office:

            self.ready_for_next_office = False

            self.get_logger().info(
                f'Confirmed Bayesian observation: {observed_color}, '
                f'stable_count: {self.stable_count}'
            )

            self.handle_office_entry(
                observed_color
            )

    def classify_surface(self, r, g, b):
        rgb = (r, g, b)

        closest = min(
            RGB_REFERENCES,
            key=lambda color: sum(
                (measured - reference) ** 2
                for measured, reference in zip(
                    rgb,
                    RGB_REFERENCES[color]
                )
            )
        )

        self.predicted_color = closest.upper()

        distance_sq = sum(
            (measured - reference) ** 2
            for measured, reference in zip(
                rgb,
                RGB_REFERENCES[closest]
            )
        )

        # Reject samples outside the calibrated RGB neighborhood.
        if distance_sq > COLOR_THRESHOLD ** 2:
            return "UNKNOWN"

        # Channel dominance provides an extra blue/green discriminator.
        if closest in ("blue", "green"):
            if g > r and g > b:
                closest = "green"
            else:
                closest = "blue"

            self.predicted_color = closest.upper()

        if closest in ("tape", "floor"):
            return "PATH"

        return "OFFICE"

    def handle_initial_observation(self, observed_color):
        """Use a measurement-only update before any confirmed travel."""

        self.get_logger().info(
            f'Initial office observation: {observed_color}'
        )

        estimated_office, confidence = self.localizer.update(
            observed_color,
            moved_forward=False
        )

        self.initial_observation_done = True

        self.publish_localization(
            estimated_office,
            confidence
        )

    def handle_office_entry(self, observed_color):
        estimated_office, confidence = self.localizer.update(
            observed_color,
            moved_forward=True
        )

        self.publish_localization(
            estimated_office,
            confidence
        )

    def publish_localization(self, estimated_office, confidence):
        self.estimated_office = estimated_office
        self.localization_confidence = confidence

        belief_msg = Float64MultiArray()
        belief_msg.data = self.localizer.belief.tolist()

        self.belief_pub.publish(belief_msg)

        estimate_msg = UInt32()
        estimate_msg.data = estimated_office

        self.estimate_pub.publish(estimate_msg)

        self.get_logger().info(
            f'Estimated office: {estimated_office}, '
            f'confidence: {confidence:.3f}'
        )

        self.get_logger().info(
            'Belief (offices 2-12): '
            f'{np.round(self.localizer.belief, 3)}'
        )

    def control_loop(self):
        """Drive through offices, line-follow PATH, and creep through UNKNOWN."""

        command = TwistStamped()

        command.header.stamp = (
            self.get_clock().now().to_msg()
        )

        if self.done:
            pass

        elif self.surface == "OFFICE":

            command.twist.linear.x = LINEAR_SPEED

        elif (
            self.surface == "PATH"
            and self.line_index is not None
        ):

            error = self.line_index - LINE_CENTER

            command.twist.linear.x = LINEAR_SPEED

            command.twist.angular.z = (
                -LINE_KP * error
            )

        elif self.surface == "UNKNOWN":
            command.twist.linear.x = 0.02

        self.cmd_pub.publish(command)

    def stop_robot(self):
        command = TwistStamped()

        command.header.stamp = (
            self.get_clock().now().to_msg()
        )

        self.cmd_pub.publish(command)

    def log_status(self):
        self.get_logger().info(
            f'surface={self.surface or "UNKNOWN"} '
            f'rgb={self.rgb_value} '
            f'predicted_color={self.predicted_color} '
            f'line_idx={self.line_index} '
            f'ready_for_next_office={self.ready_for_next_office} '
            f'initial_observed={self.initial_observation_done} '
            f'office_belief={np.round(self.localizer.belief, 3)} '
            f'estimated_office={self.estimated_office} '
            f'confidence={self.localization_confidence} '
            f'done={self.done}'
        )

def main():

    rclpy.init(
        signal_handler_options=SignalHandlerOptions.NO
    )

    node = FinalProject()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:

        if rclpy.ok():
            node.stop_robot()

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
