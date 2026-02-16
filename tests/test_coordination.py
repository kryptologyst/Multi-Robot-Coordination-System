"""Test suite for multi-robot coordination system."""

import unittest
import numpy as np
from src.robot import Robot, RobotConfig, RobotState
from src.coordination import MultiRobotCoordination, CoordinationStrategy, EnvironmentConfig
from src.visualization import PerformanceEvaluator


class TestRobot(unittest.TestCase):
    """Test cases for Robot class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = RobotConfig()
        self.robot = Robot(0, (0.0, 0.0), (5.0, 5.0), self.config)
        
    def test_robot_initialization(self):
        """Test robot initialization."""
        self.assertEqual(self.robot.id, 0)
        np.testing.assert_array_equal(self.robot.position, np.array([0.0, 0.0]))
        np.testing.assert_array_equal(self.robot.target, np.array([5.0, 5.0]))
        self.assertEqual(self.robot.state, RobotState.IDLE)
        
    def test_move_towards_target(self):
        """Test robot movement towards target."""
        initial_position = self.robot.position.copy()
        self.robot.move_towards_target(dt=0.1)
        
        # Robot should move towards target
        self.assertTrue(np.linalg.norm(self.robot.position - initial_position) > 0)
        
    def test_collision_detection(self):
        """Test collision detection between robots."""
        robot1 = Robot(0, (0.0, 0.0), (5.0, 5.0), self.config)
        robot2 = Robot(1, (0.5, 0.0), (5.0, 5.0), self.config)
        
        # Should detect collision when robots are too close
        self.assertTrue(robot1.is_collision_with(robot2))
        
        # Move robot2 away
        robot2.position = np.array([2.0, 0.0])
        self.assertFalse(robot1.is_collision_with(robot2))
        
    def test_sensor_data(self):
        """Test sensor data collection."""
        robot1 = Robot(0, (0.0, 0.0), (5.0, 5.0), self.config)
        robot2 = Robot(1, (2.0, 0.0), (5.0, 5.0), self.config)
        
        sensor_data = robot1.get_sensor_data([robot2])
        
        self.assertIn('position', sensor_data)
        self.assertIn('nearby_robots', sensor_data)
        self.assertEqual(len(sensor_data['nearby_robots']), 1)


class TestMultiRobotCoordination(unittest.TestCase):
    """Test cases for MultiRobotCoordination class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.env_config = EnvironmentConfig(area_size=(10.0, 10.0))
        self.robot_config = RobotConfig()
        
    def test_coordination_initialization(self):
        """Test coordination system initialization."""
        coordination = MultiRobotCoordination(
            num_robots=3,
            config=self.env_config,
            robot_config=self.robot_config
        )
        
        self.assertEqual(len(coordination.robots), 3)
        self.assertEqual(len(coordination.targets), 3)
        
    def test_collision_avoidance(self):
        """Test collision avoidance behavior."""
        coordination = MultiRobotCoordination(
            num_robots=2,
            config=self.env_config,
            robot_config=self.robot_config
        )
        
        # Place robots close together
        coordination.robots[0].position = np.array([0.0, 0.0])
        coordination.robots[1].position = np.array([0.5, 0.0])
        
        initial_collision_count = coordination.collision_count
        coordination.update()
        
        # Should detect collision
        self.assertGreater(coordination.collision_count, initial_collision_count)
        
    def test_performance_metrics(self):
        """Test performance metrics calculation."""
        coordination = MultiRobotCoordination(
            num_robots=2,
            config=self.env_config,
            robot_config=self.robot_config
        )
        
        metrics = coordination.get_performance_metrics()
        
        self.assertIn('success_rate', metrics)
        self.assertIn('collision_count', metrics)
        self.assertIn('simulation_time', metrics)
        self.assertGreaterEqual(metrics['success_rate'], 0.0)
        self.assertLessEqual(metrics['success_rate'], 1.0)


class TestPathPlanner(unittest.TestCase):
    """Test cases for path planning."""
    
    def test_astar_pathfinding(self):
        """Test A* pathfinding algorithm."""
        from src.coordination import PathPlanner
        
        planner = PathPlanner(grid_resolution=0.5)
        
        start = np.array([0.0, 0.0])
        goal = np.array([5.0, 5.0])
        obstacles = [(2.0, 2.0, 1.0)]
        area_size = (10.0, 10.0)
        
        path = planner.plan_path(start, goal, obstacles, area_size)
        
        self.assertIsInstance(path, list)
        if path:  # If path found
            self.assertTrue(len(path) >= 2)
            np.testing.assert_array_almost_equal(path[0], start, decimal=1)
            np.testing.assert_array_almost_equal(path[-1], goal, decimal=1)


class TestTaskAssignment(unittest.TestCase):
    """Test cases for task assignment."""
    
    def test_hungarian_assignment(self):
        """Test Hungarian assignment algorithm."""
        from src.coordination import TaskAssignment
        
        robots = [
            Robot(0, (0.0, 0.0), (0.0, 0.0)),
            Robot(1, (1.0, 0.0), (0.0, 0.0))
        ]
        targets = [np.array([5.0, 5.0]), np.array([6.0, 6.0])]
        
        assignment = TaskAssignment.hungarian_assignment(robots, targets)
        
        self.assertIsInstance(assignment, dict)
        self.assertEqual(len(assignment), len(robots))


if __name__ == '__main__':
    unittest.main()
