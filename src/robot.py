"""Core robot model and basic movement primitives."""

import numpy as np
from typing import Tuple, List, Optional, Dict, Any
from dataclasses import dataclass
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class RobotState(Enum):
    """Robot operational states."""
    IDLE = "idle"
    MOVING = "moving"
    COLLISION_AVOIDANCE = "collision_avoidance"
    TASK_COMPLETE = "task_complete"
    ERROR = "error"


@dataclass
class RobotConfig:
    """Robot configuration parameters."""
    max_velocity: float = 1.0
    max_acceleration: float = 2.0
    collision_radius: float = 0.5
    communication_range: float = 5.0
    battery_capacity: float = 100.0
    sensor_range: float = 3.0


class Robot:
    """Individual robot model with basic movement and sensing capabilities.
    
    Attributes:
        position: Current 2D position [x, y]
        target: Target 2D position [x, y]
        velocity: Current velocity vector [vx, vy]
        state: Current robot state
        config: Robot configuration parameters
        id: Unique robot identifier
        battery_level: Current battery level (0-100)
        path: Planned path to target
    """
    
    def __init__(
        self,
        robot_id: int,
        position: Tuple[float, float],
        target: Tuple[float, float],
        config: Optional[RobotConfig] = None
    ):
        """Initialize robot with position and target.
        
        Args:
            robot_id: Unique identifier for the robot
            position: Initial position (x, y)
            target: Target position (x, y)
            config: Robot configuration parameters
        """
        self.id = robot_id
        self.position = np.array(position, dtype=np.float64)
        self.target = np.array(target, dtype=np.float64)
        self.velocity = np.zeros(2, dtype=np.float64)
        self.state = RobotState.IDLE
        self.config = config or RobotConfig()
        self.battery_level = self.config.battery_capacity
        self.path: List[np.ndarray] = []
        self._last_position = self.position.copy()
        self._collision_history: List[float] = []
        
    def move_towards_target(self, dt: float = 0.1) -> None:
        """Move robot towards target using simple proportional control.
        
        Args:
            dt: Time step for integration
        """
        if self.state == RobotState.TASK_COMPLETE:
            return
            
        direction = self.target - self.position
        distance = np.linalg.norm(direction)
        
        if distance < 0.1:  # Reached target
            self.state = RobotState.TASK_COMPLETE
            self.velocity = np.zeros(2)
            return
            
        # Calculate desired velocity
        if distance > 0:
            desired_velocity = direction / distance * self.config.max_velocity
        else:
            desired_velocity = np.zeros(2)
            
        # Simple velocity control with acceleration limits
        velocity_error = desired_velocity - self.velocity
        max_velocity_change = self.config.max_acceleration * dt
        
        if np.linalg.norm(velocity_error) > max_velocity_change:
            velocity_error = velocity_error / np.linalg.norm(velocity_error) * max_velocity_change
            
        self.velocity += velocity_error
        
        # Update position
        self._last_position = self.position.copy()
        self.position += self.velocity * dt
        
        # Update battery (simple linear consumption)
        self.battery_level -= np.linalg.norm(self.velocity) * dt * 0.1
        self.battery_level = max(0, self.battery_level)
        
        if self.state == RobotState.IDLE and np.linalg.norm(self.velocity) > 0.01:
            self.state = RobotState.MOVING
            
    def avoid_collision(self, other_robots: List['Robot'], dt: float = 0.1) -> None:
        """Implement simple collision avoidance behavior.
        
        Args:
            other_robots: List of other robots to avoid
            dt: Time step for integration
        """
        avoidance_force = np.zeros(2)
        
        for other_robot in other_robots:
            if other_robot.id == self.id:
                continue
                
            distance = np.linalg.norm(self.position - other_robot.position)
            min_distance = self.config.collision_radius + other_robot.config.collision_radius
            
            if distance < min_distance * 2:  # Start avoiding when getting close
                # Calculate repulsive force
                direction = self.position - other_robot.position
                if np.linalg.norm(direction) > 0:
                    direction = direction / np.linalg.norm(direction)
                    force_magnitude = (min_distance * 2 - distance) / min_distance
                    avoidance_force += direction * force_magnitude * 2.0
                    
        if np.linalg.norm(avoidance_force) > 0:
            self.state = RobotState.COLLISION_AVOIDANCE
            # Apply avoidance force as velocity adjustment
            avoidance_velocity = avoidance_force * self.config.max_velocity
            self.velocity += avoidance_velocity * dt
            
            # Limit velocity
            if np.linalg.norm(self.velocity) > self.config.max_velocity:
                self.velocity = self.velocity / np.linalg.norm(self.velocity) * self.config.max_velocity
                
    def get_sensor_data(self, other_robots: List['Robot']) -> Dict[str, Any]:
        """Get sensor data about nearby robots.
        
        Args:
            other_robots: List of all robots in the system
            
        Returns:
            Dictionary containing sensor data
        """
        nearby_robots = []
        
        for robot in other_robots:
            if robot.id == self.id:
                continue
                
            distance = np.linalg.norm(self.position - robot.position)
            if distance <= self.config.sensor_range:
                nearby_robots.append({
                    'id': robot.id,
                    'position': robot.position.copy(),
                    'velocity': robot.velocity.copy(),
                    'distance': distance,
                    'state': robot.state
                })
                
        return {
            'position': self.position.copy(),
            'velocity': self.velocity.copy(),
            'target': self.target.copy(),
            'state': self.state,
            'battery_level': self.battery_level,
            'nearby_robots': nearby_robots
        }
        
    def is_collision_with(self, other_robot: 'Robot') -> bool:
        """Check if this robot is colliding with another robot.
        
        Args:
            other_robot: Other robot to check collision with
            
        Returns:
            True if collision detected
        """
        distance = np.linalg.norm(self.position - other_robot.position)
        min_distance = self.config.collision_radius + other_robot.config.collision_radius
        return distance < min_distance
        
    def distance_to_target(self) -> float:
        """Calculate distance to target.
        
        Returns:
            Distance to target position
        """
        return np.linalg.norm(self.target - self.position)
        
    def is_at_target(self, tolerance: float = 0.1) -> bool:
        """Check if robot has reached its target.
        
        Args:
            tolerance: Distance tolerance for target reaching
            
        Returns:
            True if robot is at target
        """
        return self.distance_to_target() < tolerance
        
    def reset(self, position: Tuple[float, float], target: Tuple[float, float]) -> None:
        """Reset robot to new position and target.
        
        Args:
            position: New position (x, y)
            target: New target (x, y)
        """
        self.position = np.array(position, dtype=np.float64)
        self.target = np.array(target, dtype=np.float64)
        self.velocity = np.zeros(2, dtype=np.float64)
        self.state = RobotState.IDLE
        self.battery_level = self.config.battery_capacity
        self.path = []
        self._last_position = self.position.copy()
        self._collision_history = []
