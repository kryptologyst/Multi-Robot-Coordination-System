"""Main simulation script for multi-robot coordination."""

import numpy as np
import argparse
import logging
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
import time

from src.coordination import MultiRobotCoordination, CoordinationStrategy, EnvironmentConfig
from src.robot import RobotConfig
from src.visualization import MultiRobotVisualizer, PerformanceEvaluator

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_environment_config(config: Dict[str, Any]) -> EnvironmentConfig:
    """Create environment configuration from config dict.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Environment configuration
    """
    env_config = config.get('environment', {})
    return EnvironmentConfig(
        area_size=tuple(env_config.get('area_size', [10.0, 10.0])),
        obstacles=env_config.get('obstacles', []),
        time_step=env_config.get('time_step', 0.1),
        max_simulation_time=env_config.get('max_simulation_time', 100.0),
        collision_threshold=env_config.get('collision_threshold', 0.3)
    )


def create_robot_config(config: Dict[str, Any]) -> RobotConfig:
    """Create robot configuration from config dict.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Robot configuration
    """
    robot_config = config.get('robot', {})
    return RobotConfig(
        max_velocity=robot_config.get('max_velocity', 1.0),
        max_acceleration=robot_config.get('max_acceleration', 2.0),
        collision_radius=robot_config.get('collision_radius', 0.5),
        communication_range=robot_config.get('communication_range', 5.0),
        battery_capacity=robot_config.get('battery_capacity', 100.0),
        sensor_range=robot_config.get('sensor_range', 3.0)
    )


def run_single_simulation(
    num_robots: int,
    strategy: CoordinationStrategy,
    env_config: EnvironmentConfig,
    robot_config: RobotConfig,
    visualize: bool = True
) -> None:
    """Run a single simulation with specified parameters.
    
    Args:
        num_robots: Number of robots
        strategy: Coordination strategy
        env_config: Environment configuration
        robot_config: Robot configuration
        visualize: Whether to show visualization
    """
    logger.info(f"Starting simulation with {num_robots} robots using {strategy.value} strategy")
    
    # Create coordination system
    coordination_system = MultiRobotCoordination(
        num_robots=num_robots,
        config=env_config,
        robot_config=robot_config,
        strategy=strategy
    )
    
    if visualize:
        # Create visualizer
        visualizer = MultiRobotVisualizer(coordination_system)
        
        # Run animation
        anim = visualizer.animate(max_frames=1000, interval=50)
        
    else:
        # Run simulation without visualization
        start_time = time.time()
        step_count = 0
        
        while coordination_system.update():
            step_count += 1
            if step_count % 100 == 0:
                metrics = coordination_system.get_performance_metrics()
                logger.info(f"Step {step_count}: {metrics['robots_at_target']}/{metrics['total_robots']} robots at target")
                
        # Final metrics
        final_metrics = coordination_system.get_performance_metrics()
        logger.info(f"Simulation completed in {final_metrics['simulation_time']:.2f}s")
        logger.info(f"Success rate: {final_metrics['success_rate']:.2%}")
        logger.info(f"Collisions: {final_metrics['collision_count']}")


def run_benchmark(
    num_robots: int,
    env_config: EnvironmentConfig,
    robot_config: RobotConfig,
    num_runs: int = 5
) -> None:
    """Run benchmark comparing different coordination strategies.
    
    Args:
        num_robots: Number of robots
        env_config: Environment configuration
        robot_config: Robot configuration
        num_runs: Number of runs per strategy
    """
    logger.info(f"Running benchmark with {num_robots} robots, {num_runs} runs per strategy")
    
    evaluator = PerformanceEvaluator()
    strategies = [
        CoordinationStrategy.CENTRALIZED,
        CoordinationStrategy.DISTRIBUTED,
        CoordinationStrategy.CONSENSUS
    ]
    
    for strategy in strategies:
        logger.info(f"Evaluating {strategy.value} strategy...")
        
        coordination_system = MultiRobotCoordination(
            num_robots=num_robots,
            config=env_config,
            robot_config=robot_config,
            strategy=strategy
        )
        
        evaluator.evaluate_strategy(coordination_system, num_runs=num_runs)
        
    # Display results
    evaluator.create_leaderboard()
    evaluator.plot_comparison()
    
    # Save results
    results_path = Path("assets") / "benchmark_results.json"
    results_path.parent.mkdir(exist_ok=True)
    evaluator.save_results(str(results_path))


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Multi-Robot Coordination Simulation")
    parser.add_argument("--config", type=str, default="config/default.yaml",
                       help="Configuration file path")
    parser.add_argument("--num-robots", type=int, default=5,
                       help="Number of robots")
    parser.add_argument("--strategy", type=str, default="centralized",
                       choices=["centralized", "distributed", "consensus"],
                       help="Coordination strategy")
    parser.add_argument("--benchmark", action="store_true",
                       help="Run benchmark comparing all strategies")
    parser.add_argument("--no-viz", action="store_true",
                       help="Disable visualization")
    parser.add_argument("--runs", type=int, default=5,
                       help="Number of runs for benchmark")
    
    args = parser.parse_args()
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Load configuration
    config_path = Path(args.config)
    if config_path.exists():
        config = load_config(str(config_path))
    else:
        logger.warning(f"Config file {config_path} not found, using defaults")
        config = {}
        
    # Create configurations
    env_config = create_environment_config(config)
    robot_config = create_robot_config(config)
    
    # Convert strategy string to enum
    strategy_map = {
        "centralized": CoordinationStrategy.CENTRALIZED,
        "distributed": CoordinationStrategy.DISTRIBUTED,
        "consensus": CoordinationStrategy.CONSENSUS
    }
    strategy = strategy_map[args.strategy]
    
    if args.benchmark:
        # Run benchmark
        run_benchmark(
            num_robots=args.num_robots,
            env_config=env_config,
            robot_config=robot_config,
            num_runs=args.runs
        )
    else:
        # Run single simulation
        run_single_simulation(
            num_robots=args.num_robots,
            strategy=strategy,
            env_config=env_config,
            robot_config=robot_config,
            visualize=not args.no_viz
        )


if __name__ == "__main__":
    main()
