"""Interactive demo script for multi-robot coordination."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
import time
from typing import List, Tuple

from src.coordination import MultiRobotCoordination, CoordinationStrategy, EnvironmentConfig
from src.robot import RobotConfig
from src.visualization import MultiRobotVisualizer


class InteractiveDemo:
    """Interactive demo with GUI controls."""
    
    def __init__(self):
        """Initialize interactive demo."""
        self.fig, self.ax = plt.subplots(figsize=(12, 10))
        plt.subplots_adjust(bottom=0.25)
        
        # Demo parameters
        self.num_robots = 5
        self.strategy = CoordinationStrategy.CENTRALIZED
        self.running = False
        
        # Create coordination system
        self.env_config = EnvironmentConfig(area_size=(15.0, 15.0))
        self.robot_config = RobotConfig()
        self.coordination_system = MultiRobotCoordination(
            num_robots=self.num_robots,
            config=self.env_config,
            robot_config=self.robot_config,
            strategy=self.strategy
        )
        
        self.setup_gui()
        self.update_display()
        
    def setup_gui(self):
        """Setup GUI controls."""
        # Strategy selection buttons
        ax_centralized = plt.axes([0.1, 0.15, 0.15, 0.04])
        ax_distributed = plt.axes([0.3, 0.15, 0.15, 0.04])
        ax_consensus = plt.axes([0.5, 0.15, 0.15, 0.04])
        
        self.btn_centralized = Button(ax_centralized, 'Centralized')
        self.btn_distributed = Button(ax_distributed, 'Distributed')
        self.btn_consensus = Button(ax_consensus, 'Consensus')
        
        self.btn_centralized.on_clicked(lambda x: self.set_strategy(CoordinationStrategy.CENTRALIZED))
        self.btn_distributed.on_clicked(lambda x: self.set_strategy(CoordinationStrategy.DISTRIBUTED))
        self.btn_consensus.on_clicked(lambda x: self.set_strategy(CoordinationStrategy.CONSENSUS))
        
        # Control buttons
        ax_start = plt.axes([0.7, 0.15, 0.08, 0.04])
        ax_stop = plt.axes([0.8, 0.15, 0.08, 0.04])
        ax_reset = plt.axes([0.9, 0.15, 0.08, 0.04])
        
        self.btn_start = Button(ax_start, 'Start')
        self.btn_stop = Button(ax_stop, 'Stop')
        self.btn_reset = Button(ax_reset, 'Reset')
        
        self.btn_start.on_clicked(self.start_simulation)
        self.btn_stop.on_clicked(self.stop_simulation)
        self.btn_reset.on_clicked(self.reset_simulation)
        
        # Number of robots slider
        ax_robots = plt.axes([0.1, 0.05, 0.3, 0.03])
        self.slider_robots = Slider(ax_robots, 'Robots', 2, 10, valinit=self.num_robots, valstep=1)
        self.slider_robots.on_changed(self.set_num_robots)
        
        # Velocity slider
        ax_velocity = plt.axes([0.5, 0.05, 0.3, 0.03])
        self.slider_velocity = Slider(ax_velocity, 'Max Velocity', 0.5, 3.0, valinit=self.robot_config.max_velocity)
        self.slider_velocity.on_changed(self.set_max_velocity)
        
    def set_strategy(self, strategy: CoordinationStrategy):
        """Set coordination strategy."""
        self.strategy = strategy
        self.coordination_system.strategy = strategy
        self.update_display()
        
    def set_num_robots(self, val):
        """Set number of robots."""
        self.num_robots = int(val)
        self.reset_simulation()
        
    def set_max_velocity(self, val):
        """Set maximum velocity."""
        self.robot_config.max_velocity = val
        for robot in self.coordination_system.robots:
            robot.config.max_velocity = val
            
    def start_simulation(self, event):
        """Start simulation."""
        self.running = True
        self.run_simulation()
        
    def stop_simulation(self, event):
        """Stop simulation."""
        self.running = False
        
    def reset_simulation(self, event=None):
        """Reset simulation."""
        self.running = False
        self.coordination_system = MultiRobotCoordination(
            num_robots=self.num_robots,
            config=self.env_config,
            robot_config=self.robot_config,
            strategy=self.strategy
        )
        self.update_display()
        
    def run_simulation(self):
        """Run simulation loop."""
        while self.running and self.coordination_system.update():
            self.update_display()
            plt.pause(0.05)  # Small delay for visualization
            
            # Check if all robots reached targets
            if all(robot.is_at_target() for robot in self.coordination_system.robots):
                self.running = False
                print("All robots reached their targets!")
                
    def update_display(self):
        """Update the display."""
        self.ax.clear()
        self.ax.set_xlim(0, self.env_config.area_size[0])
        self.ax.set_ylim(0, self.env_config.area_size[1])
        self.ax.set_aspect('equal')
        self.ax.grid(True, alpha=0.3)
        self.ax.set_title(f"Multi-Robot Coordination Demo - {self.strategy.value.title()}")
        self.ax.set_xlabel("X Position (m)")
        self.ax.set_ylabel("Y Position (m)")
        
        # Draw obstacles
        for obs_x, obs_y, obs_radius in self.env_config.obstacles:
            circle = plt.Circle((obs_x, obs_y), obs_radius, color='black', alpha=0.7)
            self.ax.add_patch(circle)
            
        # Plot robots
        colors = plt.cm.tab10(np.linspace(0, 1, len(self.coordination_system.robots)))
        
        for i, robot in enumerate(self.coordination_system.robots):
            # Robot position
            robot_circle = plt.Circle(
                (robot.position[0], robot.position[1]),
                robot.config.collision_radius,
                color=colors[i],
                alpha=0.7
            )
            self.ax.add_patch(robot_circle)
            
            # Robot ID
            self.ax.text(robot.position[0], robot.position[1], str(robot.id),
                        ha='center', va='center', fontweight='bold', color='white')
            
            # Velocity vector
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
            comm_circle = plt.Circle(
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
        
        plt.draw()
        
    def run(self):
        """Run the interactive demo."""
        plt.show()


def run_quick_demo():
    """Run a quick demonstration of the system."""
    print("Multi-Robot Coordination Quick Demo")
    print("=" * 40)
    
    # Create coordination system
    env_config = EnvironmentConfig(area_size=(12.0, 12.0))
    robot_config = RobotConfig(max_velocity=2.0)
    
    strategies = [
        CoordinationStrategy.CENTRALIZED,
        CoordinationStrategy.DISTRIBUTED,
        CoordinationStrategy.CONSENSUS
    ]
    
    for strategy in strategies:
        print(f"\nTesting {strategy.value} strategy...")
        
        coordination = MultiRobotCoordination(
            num_robots=4,
            config=env_config,
            robot_config=robot_config,
            strategy=strategy
        )
        
        # Run simulation
        start_time = time.time()
        step_count = 0
        
        while coordination.update():
            step_count += 1
            if step_count % 50 == 0:
                metrics = coordination.get_performance_metrics()
                print(f"  Step {step_count}: {metrics['robots_at_target']}/{metrics['total_robots']} robots at target")
                
        # Final results
        final_metrics = coordination.get_performance_metrics()
        elapsed_time = time.time() - start_time
        
        print(f"  Completed in {elapsed_time:.2f}s")
        print(f"  Success rate: {final_metrics['success_rate']:.2%}")
        print(f"  Collisions: {final_metrics['collision_count']}")
        print(f"  Efficiency: {final_metrics['efficiency']:.2f}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Multi-Robot Coordination Demo")
    parser.add_argument("--interactive", action="store_true",
                       help="Run interactive demo with GUI")
    parser.add_argument("--quick", action="store_true",
                       help="Run quick demonstration")
    
    args = parser.parse_args()
    
    if args.interactive:
        demo = InteractiveDemo()
        demo.run()
    elif args.quick:
        run_quick_demo()
    else:
        print("Choose --interactive or --quick demo mode")
