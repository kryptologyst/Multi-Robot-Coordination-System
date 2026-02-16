"""Multi-robot coordination system with centralized and distributed control strategies."""

import numpy as np
from typing import List, Tuple, Dict, Any, Optional, Set
from dataclasses import dataclass
from enum import Enum
import heapq
import logging
from collections import deque

from .robot import Robot, RobotConfig, RobotState

logger = logging.getLogger(__name__)


class CoordinationStrategy(Enum):
    """Coordination strategy types."""
    CENTRALIZED = "centralized"
    DISTRIBUTED = "distributed"
    CONSENSUS = "consensus"
    AUCTION = "auction"


@dataclass
class EnvironmentConfig:
    """Environment configuration parameters."""
    area_size: Tuple[float, float] = (10.0, 10.0)
    obstacles: List[Tuple[float, float, float]] = None  # (x, y, radius)
    time_step: float = 0.1
    max_simulation_time: float = 100.0
    collision_threshold: float = 0.3
    
    def __post_init__(self):
        if self.obstacles is None:
            self.obstacles = []


class PathPlanner:
    """A* path planner for individual robots."""
    
    def __init__(self, grid_resolution: float = 0.1):
        """Initialize path planner.
        
        Args:
            grid_resolution: Resolution of the grid for path planning
        """
        self.grid_resolution = grid_resolution
        
    def plan_path(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        obstacles: List[Tuple[float, float, float]],
        area_size: Tuple[float, float]
    ) -> List[np.ndarray]:
        """Plan path using A* algorithm.
        
        Args:
            start: Start position
            goal: Goal position
            obstacles: List of obstacles (x, y, radius)
            area_size: Size of the environment
            
        Returns:
            List of waypoints forming the path
        """
        # Convert to grid coordinates
        start_grid = self._world_to_grid(start)
        goal_grid = self._world_to_grid(goal)
        
        # Create grid
        grid_width = int(area_size[0] / self.grid_resolution)
        grid_height = int(area_size[1] / self.grid_resolution)
        
        # Mark obstacles in grid
        grid = np.zeros((grid_height, grid_width), dtype=bool)
        for obs_x, obs_y, obs_radius in obstacles:
            obs_grid_x = int(obs_x / self.grid_resolution)
            obs_grid_y = int(obs_y / self.grid_resolution)
            obs_grid_radius = int(obs_radius / self.grid_resolution)
            
            for dx in range(-obs_grid_radius, obs_grid_radius + 1):
                for dy in range(-obs_grid_radius, obs_grid_radius + 1):
                    x, y = obs_grid_x + dx, obs_grid_y + dy
                    if (0 <= x < grid_width and 0 <= y < grid_height and
                        dx*dx + dy*dy <= obs_grid_radius*obs_grid_radius):
                        grid[y, x] = True
        
        # A* search
        path_grid = self._astar(grid, start_grid, goal_grid)
        
        # Convert back to world coordinates
        path_world = [self._grid_to_world(point) for point in path_grid]
        
        return path_world
        
    def _world_to_grid(self, pos: np.ndarray) -> Tuple[int, int]:
        """Convert world coordinates to grid coordinates."""
        return (int(pos[0] / self.grid_resolution), int(pos[1] / self.grid_resolution))
        
    def _grid_to_world(self, pos: Tuple[int, int]) -> np.ndarray:
        """Convert grid coordinates to world coordinates."""
        return np.array([pos[0] * self.grid_resolution, pos[1] * self.grid_resolution])
        
    def _astar(
        self,
        grid: np.ndarray,
        start: Tuple[int, int],
        goal: Tuple[int, int]
    ) -> List[Tuple[int, int]]:
        """A* pathfinding algorithm."""
        height, width = grid.shape
        
        def heuristic(a: Tuple[int, int], b: Tuple[int, int]) -> float:
            return np.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)
            
        def get_neighbors(pos: Tuple[int, int]) -> List[Tuple[int, int]]:
            x, y = pos
            neighbors = []
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    if dx == 0 and dy == 0:
                        continue
                    nx, ny = x + dx, y + dy
                    if (0 <= nx < width and 0 <= ny < height and not grid[ny, nx]):
                        neighbors.append((nx, ny))
            return neighbors
            
        # Priority queue: (f_score, position)
        open_set = [(0, start)]
        came_from = {}
        g_score = {start: 0}
        f_score = {start: heuristic(start, goal)}
        
        while open_set:
            current = heapq.heappop(open_set)[1]
            
            if current == goal:
                # Reconstruct path
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start)
                return path[::-1]
                
            for neighbor in get_neighbors(current):
                tentative_g_score = g_score[current] + 1
                
                if neighbor not in g_score or tentative_g_score < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g_score
                    f_score[neighbor] = tentative_g_score + heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))
                    
        return []  # No path found


class TaskAssignment:
    """Task assignment algorithms for multi-robot systems."""
    
    @staticmethod
    def hungarian_assignment(
        robots: List[Robot],
        targets: List[np.ndarray]
    ) -> Dict[int, int]:
        """Assign targets to robots using Hungarian algorithm.
        
        Args:
            robots: List of robots
            targets: List of target positions
            
        Returns:
            Dictionary mapping robot_id to target_index
        """
        if len(robots) != len(targets):
            logger.warning("Number of robots and targets don't match")
            
        # Create cost matrix
        n = len(robots)
        cost_matrix = np.zeros((n, n))
        
        for i, robot in enumerate(robots):
            for j, target in enumerate(targets):
                cost_matrix[i, j] = np.linalg.norm(robot.position - target)
                
        # Simple greedy assignment (Hungarian algorithm would be more optimal)
        assignment = {}
        used_targets = set()
        
        for robot_idx in range(n):
            best_target = None
            best_cost = float('inf')
            
            for target_idx in range(n):
                if target_idx not in used_targets:
                    cost = cost_matrix[robot_idx, target_idx]
                    if cost < best_cost:
                        best_cost = cost
                        best_target = target_idx
                        
            if best_target is not None:
                assignment[robots[robot_idx].id] = best_target
                used_targets.add(best_target)
                
        return assignment


class MultiRobotCoordination:
    """Multi-robot coordination system with various control strategies."""
    
    def __init__(
        self,
        num_robots: int,
        config: Optional[EnvironmentConfig] = None,
        robot_config: Optional[RobotConfig] = None,
        strategy: CoordinationStrategy = CoordinationStrategy.CENTRALIZED
    ):
        """Initialize multi-robot coordination system.
        
        Args:
            num_robots: Number of robots in the system
            config: Environment configuration
            robot_config: Robot configuration
            strategy: Coordination strategy to use
        """
        self.num_robots = num_robots
        self.config = config or EnvironmentConfig()
        self.robot_config = robot_config or RobotConfig()
        self.strategy = strategy
        
        self.robots: List[Robot] = []
        self.targets: List[np.ndarray] = []
        self.path_planner = PathPlanner()
        self.task_assignment = TaskAssignment()
        
        self.collision_count = 0
        self.total_distance_traveled = 0.0
        self.simulation_time = 0.0
        
        self._initialize_robots()
        
    def _initialize_robots(self) -> None:
        """Initialize robots with random positions and targets."""
        np.random.seed(42)  # Deterministic initialization
        
        for i in range(self.num_robots):
            # Generate random start position
            start_x = np.random.uniform(0.5, self.config.area_size[0] - 0.5)
            start_y = np.random.uniform(0.5, self.config.area_size[1] - 0.5)
            
            # Generate random target position
            target_x = np.random.uniform(0.5, self.config.area_size[0] - 0.5)
            target_y = np.random.uniform(0.5, self.config.area_size[1] - 0.5)
            
            robot = Robot(
                robot_id=i,
                position=(start_x, start_y),
                target=(target_x, target_y),
                config=self.robot_config
            )
            
            self.robots.append(robot)
            self.targets.append(np.array([target_x, target_y]))
            
    def update(self) -> bool:
        """Update the multi-robot system for one time step.
        
        Returns:
            True if simulation should continue, False if all robots reached targets
        """
        self.simulation_time += self.config.time_step
        
        # Check if all robots have reached their targets
        if all(robot.is_at_target() for robot in self.robots):
            return False
            
        # Update robots based on coordination strategy
        if self.strategy == CoordinationStrategy.CENTRALIZED:
            self._update_centralized()
        elif self.strategy == CoordinationStrategy.DISTRIBUTED:
            self._update_distributed()
        elif self.strategy == CoordinationStrategy.CONSENSUS:
            self._update_consensus()
        else:
            self._update_centralized()  # Default fallback
            
        # Check for collisions
        self._check_collisions()
        
        # Update metrics
        self._update_metrics()
        
        return True
        
    def _update_centralized(self) -> None:
        """Update robots using centralized coordination."""
        # Plan paths for all robots
        for robot in self.robots:
            if not robot.is_at_target():
                path = self.path_planner.plan_path(
                    robot.position,
                    robot.target,
                    self.config.obstacles,
                    self.config.area_size
                )
                robot.path = path
                
        # Move robots towards their targets with collision avoidance
        for robot in self.robots:
            robot.move_towards_target(self.config.time_step)
            robot.avoid_collision(self.robots, self.config.time_step)
            
    def _update_distributed(self) -> None:
        """Update robots using distributed coordination."""
        # Each robot makes local decisions based on sensor data
        for robot in self.robots:
            if robot.is_at_target():
                continue
                
            sensor_data = robot.get_sensor_data(self.robots)
            
            # Simple distributed behavior: move towards target while avoiding others
            robot.move_towards_target(self.config.time_step)
            
            # Enhanced collision avoidance for distributed control
            robot.avoid_collision(self.robots, self.config.time_step)
            
    def _update_consensus(self) -> None:
        """Update robots using consensus-based coordination."""
        # Implement consensus algorithm for velocity coordination
        for robot in self.robots:
            if robot.is_at_target():
                continue
                
            # Get neighbors within communication range
            neighbors = []
            for other_robot in self.robots:
                if other_robot.id != robot.id:
                    distance = np.linalg.norm(robot.position - other_robot.position)
                    if distance <= robot.config.communication_range:
                        neighbors.append(other_robot)
                        
            # Consensus velocity update
            if neighbors:
                avg_velocity = np.mean([n.velocity for n in neighbors], axis=0)
                consensus_weight = 0.3
                robot.velocity = (1 - consensus_weight) * robot.velocity + consensus_weight * avg_velocity
                
            robot.move_towards_target(self.config.time_step)
            robot.avoid_collision(self.robots, self.config.time_step)
            
    def _check_collisions(self) -> None:
        """Check for collisions between robots."""
        for i in range(len(self.robots)):
            for j in range(i + 1, len(self.robots)):
                if self.robots[i].is_collision_with(self.robots[j]):
                    self.collision_count += 1
                    logger.warning(f"Collision detected between robots {i} and {j}")
                    
    def _update_metrics(self) -> None:
        """Update performance metrics."""
        for robot in self.robots:
            distance_moved = np.linalg.norm(robot.position - robot._last_position)
            self.total_distance_traveled += distance_moved
            
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get current performance metrics.
        
        Returns:
            Dictionary containing performance metrics
        """
        robots_at_target = sum(1 for robot in self.robots if robot.is_at_target())
        avg_battery_level = np.mean([robot.battery_level for robot in self.robots])
        
        return {
            'simulation_time': self.simulation_time,
            'robots_at_target': robots_at_target,
            'total_robots': self.num_robots,
            'collision_count': self.collision_count,
            'total_distance_traveled': self.total_distance_traveled,
            'avg_battery_level': avg_battery_level,
            'success_rate': robots_at_target / self.num_robots,
            'efficiency': robots_at_target / max(self.simulation_time, 1.0)
        }
        
    def reset(self) -> None:
        """Reset the simulation."""
        self.robots.clear()
        self.targets.clear()
        self.collision_count = 0
        self.total_distance_traveled = 0.0
        self.simulation_time = 0.0
        self._initialize_robots()
        
    def set_targets(self, targets: List[Tuple[float, float]]) -> None:
        """Set new targets for all robots.
        
        Args:
            targets: List of target positions
        """
        if len(targets) != len(self.robots):
            raise ValueError("Number of targets must match number of robots")
            
        self.targets = [np.array(target) for target in targets]
        
        # Assign targets using task assignment algorithm
        assignment = self.task_assignment.hungarian_assignment(self.robots, self.targets)
        
        for robot in self.robots:
            target_idx = assignment.get(robot.id, robot.id)
            robot.target = self.targets[target_idx]
            robot.state = RobotState.IDLE
