"""Visualization and evaluation system for multi-robot coordination."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle
from typing import List, Dict, Any, Optional, Tuple
import logging
from dataclasses import dataclass
import json
import time

from .robot import Robot, RobotState
from .coordination import MultiRobotCoordination, CoordinationStrategy

logger = logging.getLogger(__name__)


@dataclass
class EvaluationMetrics:
    """Comprehensive evaluation metrics for multi-robot coordination."""
    success_rate: float
    collision_count: int
    total_distance: float
    simulation_time: float
    avg_battery_level: float
    efficiency: float
    path_optimality: float
    formation_error: float
    communication_overhead: float


class MultiRobotVisualizer:
    """Real-time visualization for multi-robot coordination."""
    
    def __init__(self, coordination_system: MultiRobotCoordination):
        """Initialize visualizer.
        
        Args:
            coordination_system: Multi-robot coordination system to visualize
        """
        self.coordination_system = coordination_system
        self.fig, self.ax = plt.subplots(figsize=(12, 10))
        self.setup_plot()
        
        # Animation data
        self.robot_positions_history: List[List[np.ndarray]] = []
        self.target_positions: List[np.ndarray] = []
        
    def setup_plot(self) -> None:
        """Setup the matplotlib plot."""
        self.ax.set_xlim(0, self.coordination_system.config.area_size[0])
        self.ax.set_ylim(0, self.coordination_system.config.area_size[1])
        self.ax.set_aspect('equal')
        self.ax.grid(True, alpha=0.3)
        self.ax.set_title(f"Multi-Robot Coordination - {self.coordination_system.strategy.value.title()}")
        self.ax.set_xlabel("X Position (m)")
        self.ax.set_ylabel("Y Position (m)")
        
        # Draw obstacles
        for obs_x, obs_y, obs_radius in self.coordination_system.config.obstacles:
            circle = Circle((obs_x, obs_y), obs_radius, color='black', alpha=0.7)
            self.ax.add_patch(circle)
            
    def update_visualization(self) -> None:
        """Update the visualization with current robot positions."""
        self.ax.clear()
        self.setup_plot()
        
        # Plot robots
        colors = plt.cm.tab10(np.linspace(0, 1, len(self.coordination_system.robots)))
        
        for i, robot in enumerate(self.coordination_system.robots):
            # Robot position
            robot_circle = Circle(
                (robot.position[0], robot.position[1]),
                robot.config.collision_radius,
                color=colors[i],
                alpha=0.7,
                label=f"Robot {robot.id}"
            )
            self.ax.add_patch(robot_circle)
            
            # Robot velocity vector
            if np.linalg.norm(robot.velocity) > 0.01:
                self.ax.arrow(
                    robot.position[0], robot.position[1],
                    robot.velocity[0] * 0.5, robot.velocity[1] * 0.5,
                    head_width=0.1, head_length=0.1, fc=colors[i], ec=colors[i]
                )
                
            # Target position
            self.ax.scatter(
                robot.target[0], robot.target[1],
                color=colors[i], marker='x', s=100, linewidth=3
            )
            
            # Communication range
            comm_circle = Circle(
                (robot.position[0], robot.position[1]),
                robot.config.communication_range,
                fill=False,
                linestyle='--',
                color=colors[i],
                alpha=0.3
            )
            self.ax.add_patch(comm_circle)
            
        # Add metrics text
        metrics = self.coordination_system.get_performance_metrics()
        metrics_text = (
            f"Time: {metrics['simulation_time']:.1f}s\n"
            f"At Target: {metrics['robots_at_target']}/{metrics['total_robots']}\n"
            f"Collisions: {metrics['collision_count']}\n"
            f"Success Rate: {metrics['success_rate']:.2%}\n"
            f"Efficiency: {metrics['efficiency']:.2f}"
        )
        self.ax.text(0.02, 0.98, metrics_text, transform=self.ax.transAxes,
                    verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        
    def animate(self, max_frames: int = 1000, interval: int = 50) -> None:
        """Animate the multi-robot coordination.
        
        Args:
            max_frames: Maximum number of frames to animate
            interval: Animation interval in milliseconds
        """
        def animate_frame(frame):
            if not self.coordination_system.update():
                return  # Simulation complete
                
            self.update_visualization()
            
        anim = animation.FuncAnimation(
            self.fig, animate_frame, frames=max_frames,
            interval=interval, repeat=False, blit=False
        )
        
        plt.show()
        return anim


class PerformanceEvaluator:
    """Comprehensive performance evaluation for multi-robot coordination."""
    
    def __init__(self):
        """Initialize performance evaluator."""
        self.results: Dict[str, List[EvaluationMetrics]] = {}
        
    def evaluate_strategy(
        self,
        coordination_system: MultiRobotCoordination,
        num_runs: int = 10,
        max_time: float = 100.0
    ) -> EvaluationMetrics:
        """Evaluate a coordination strategy over multiple runs.
        
        Args:
            coordination_system: Coordination system to evaluate
            num_runs: Number of evaluation runs
            max_time: Maximum simulation time per run
            
        Returns:
            Average evaluation metrics
        """
        strategy_name = coordination_system.strategy.value
        self.results[strategy_name] = []
        
        for run in range(num_runs):
            logger.info(f"Evaluating {strategy_name} - Run {run + 1}/{num_runs}")
            
            # Reset system for new run
            coordination_system.reset()
            
            # Run simulation
            start_time = time.time()
            while coordination_system.update():
                if coordination_system.simulation_time >= max_time:
                    break
                    
            # Calculate metrics
            metrics = self._calculate_metrics(coordination_system)
            self.results[strategy_name].append(metrics)
            
        # Return average metrics
        return self._average_metrics(self.results[strategy_name])
        
    def _calculate_metrics(self, coordination_system: MultiRobotCoordination) -> EvaluationMetrics:
        """Calculate comprehensive metrics for a simulation run.
        
        Args:
            coordination_system: Coordination system to evaluate
            
        Returns:
            Evaluation metrics
        """
        perf_metrics = coordination_system.get_performance_metrics()
        
        # Calculate path optimality (ratio of actual vs optimal path lengths)
        path_optimality = self._calculate_path_optimality(coordination_system)
        
        # Calculate formation error (if applicable)
        formation_error = self._calculate_formation_error(coordination_system)
        
        # Calculate communication overhead
        communication_overhead = self._calculate_communication_overhead(coordination_system)
        
        return EvaluationMetrics(
            success_rate=perf_metrics['success_rate'],
            collision_count=perf_metrics['collision_count'],
            total_distance=perf_metrics['total_distance_traveled'],
            simulation_time=perf_metrics['simulation_time'],
            avg_battery_level=perf_metrics['avg_battery_level'],
            efficiency=perf_metrics['efficiency'],
            path_optimality=path_optimality,
            formation_error=formation_error,
            communication_overhead=communication_overhead
        )
        
    def _calculate_path_optimality(self, coordination_system: MultiRobotCoordination) -> float:
        """Calculate path optimality ratio.
        
        Args:
            coordination_system: Coordination system to evaluate
            
        Returns:
            Path optimality ratio (higher is better)
        """
        total_optimal_distance = 0.0
        total_actual_distance = 0.0
        
        for robot in coordination_system.robots:
            # Optimal distance (straight line)
            optimal_distance = np.linalg.norm(robot.target - robot.position)
            total_optimal_distance += optimal_distance
            
            # Actual distance traveled
            actual_distance = np.linalg.norm(robot.position - robot._last_position)
            total_actual_distance += actual_distance
            
        if total_optimal_distance > 0:
            return total_optimal_distance / max(total_actual_distance, 1e-6)
        return 1.0
        
    def _calculate_formation_error(self, coordination_system: MultiRobotCoordination) -> float:
        """Calculate formation error (deviation from desired formation).
        
        Args:
            coordination_system: Coordination system to evaluate
            
        Returns:
            Formation error
        """
        if len(coordination_system.robots) < 2:
            return 0.0
            
        # Calculate average inter-robot distance
        total_distance = 0.0
        count = 0
        
        for i in range(len(coordination_system.robots)):
            for j in range(i + 1, len(coordination_system.robots)):
                distance = np.linalg.norm(
                    coordination_system.robots[i].position - 
                    coordination_system.robots[j].position
                )
                total_distance += distance
                count += 1
                
        if count > 0:
            avg_distance = total_distance / count
            # Formation error is deviation from desired spacing
            desired_spacing = 2.0  # meters
            return abs(avg_distance - desired_spacing)
            
        return 0.0
        
    def _calculate_communication_overhead(self, coordination_system: MultiRobotCoordination) -> float:
        """Calculate communication overhead.
        
        Args:
            coordination_system: Coordination system to evaluate
            
        Returns:
            Communication overhead ratio
        """
        total_communications = 0
        total_possible_communications = 0
        
        for robot in coordination_system.robots:
            sensor_data = robot.get_sensor_data(coordination_system.robots)
            total_communications += len(sensor_data['nearby_robots'])
            total_possible_communications += len(coordination_system.robots) - 1
            
        if total_possible_communications > 0:
            return total_communications / total_possible_communications
        return 0.0
        
    def _average_metrics(self, metrics_list: List[EvaluationMetrics]) -> EvaluationMetrics:
        """Calculate average metrics from multiple runs.
        
        Args:
            metrics_list: List of metrics from multiple runs
            
        Returns:
            Average metrics
        """
        if not metrics_list:
            return EvaluationMetrics(0, 0, 0, 0, 0, 0, 0, 0, 0)
            
        return EvaluationMetrics(
            success_rate=np.mean([m.success_rate for m in metrics_list]),
            collision_count=int(np.mean([m.collision_count for m in metrics_list])),
            total_distance=np.mean([m.total_distance for m in metrics_list]),
            simulation_time=np.mean([m.simulation_time for m in metrics_list]),
            avg_battery_level=np.mean([m.avg_battery_level for m in metrics_list]),
            efficiency=np.mean([m.efficiency for m in metrics_list]),
            path_optimality=np.mean([m.path_optimality for m in metrics_list]),
            formation_error=np.mean([m.formation_error for m in metrics_list]),
            communication_overhead=np.mean([m.communication_overhead for m in metrics_list])
        )
        
    def create_leaderboard(self) -> None:
        """Create and display performance leaderboard."""
        if not self.results:
            logger.warning("No results to display")
            return
            
        print("\n" + "="*80)
        print("MULTI-ROBOT COORDINATION PERFORMANCE LEADERBOARD")
        print("="*80)
        
        # Calculate average metrics for each strategy
        strategy_metrics = {}
        for strategy, metrics_list in self.results.items():
            strategy_metrics[strategy] = self._average_metrics(metrics_list)
            
        # Sort by success rate
        sorted_strategies = sorted(
            strategy_metrics.items(),
            key=lambda x: x[1].success_rate,
            reverse=True
        )
        
        print(f"{'Strategy':<15} {'Success':<8} {'Collisions':<10} {'Efficiency':<10} {'Path Opt':<8} {'Form Error':<10}")
        print("-" * 80)
        
        for strategy, metrics in sorted_strategies:
            print(f"{strategy:<15} {metrics.success_rate:<8.2%} {metrics.collision_count:<10} "
                  f"{metrics.efficiency:<10.2f} {metrics.path_optimality:<8.2f} {metrics.formation_error:<10.2f}")
                  
        print("="*80)
        
    def plot_comparison(self) -> None:
        """Plot comparison of different strategies."""
        if not self.results:
            logger.warning("No results to plot")
            return
            
        strategies = list(self.results.keys())
        metrics = ['success_rate', 'efficiency', 'path_optimality']
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        for i, metric in enumerate(metrics):
            values = []
            errors = []
            
            for strategy in strategies:
                metric_values = [getattr(m, metric) for m in self.results[strategy]]
                values.append(np.mean(metric_values))
                errors.append(np.std(metric_values))
                
            axes[i].bar(strategies, values, yerr=errors, capsize=5, alpha=0.7)
            axes[i].set_title(metric.replace('_', ' ').title())
            axes[i].set_ylabel('Value')
            axes[i].tick_params(axis='x', rotation=45)
            
        plt.tight_layout()
        plt.show()
        
    def save_results(self, filename: str) -> None:
        """Save evaluation results to JSON file.
        
        Args:
            filename: Output filename
        """
        results_dict = {}
        
        for strategy, metrics_list in self.results.items():
            results_dict[strategy] = []
            for metrics in metrics_list:
                results_dict[strategy].append({
                    'success_rate': metrics.success_rate,
                    'collision_count': metrics.collision_count,
                    'total_distance': metrics.total_distance,
                    'simulation_time': metrics.simulation_time,
                    'avg_battery_level': metrics.avg_battery_level,
                    'efficiency': metrics.efficiency,
                    'path_optimality': metrics.path_optimality,
                    'formation_error': metrics.formation_error,
                    'communication_overhead': metrics.communication_overhead
                })
                
        with open(filename, 'w') as f:
            json.dump(results_dict, f, indent=2)
            
        logger.info(f"Results saved to {filename}")
