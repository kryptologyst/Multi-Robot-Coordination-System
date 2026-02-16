# Multi-Robot Coordination System

Research-focused multi-robot coordination system implementing centralized, distributed, and consensus-based control strategies with collision avoidance and task assignment algorithms.

## Features

- **Multiple Coordination Strategies**: Centralized, distributed, and consensus-based control
- **Advanced Path Planning**: A* algorithm with obstacle avoidance
- **Task Assignment**: Hungarian algorithm for optimal target assignment
- **Collision Avoidance**: Real-time collision detection and avoidance
- **Comprehensive Evaluation**: Performance metrics and benchmarking
- **Real-time Visualization**: Interactive matplotlib-based visualization
- **Configurable Parameters**: YAML-based configuration system

## Installation

### Prerequisites

- Python 3.8 or higher
- pip or conda package manager

### Basic Installation

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Multi-Robot-Coordination-System.git
cd Multi-Robot-Coordination-System

# Install dependencies
pip install -r requirements.txt

# Or install in development mode
pip install -e .
```

### Optional Dependencies

For advanced features, install optional dependencies:

```bash
# Simulation and physics
pip install -r requirements.txt[simulation]

# Machine learning capabilities
pip install -r requirements.txt[learning]

# Advanced robotics libraries
pip install -r requirements.txt[robotics]
```

## Quick Start

### Basic Simulation

Run a simple multi-robot coordination simulation:

```bash
python main.py --num-robots 5 --strategy centralized
```

### Benchmark Comparison

Compare different coordination strategies:

```bash
python main.py --benchmark --num-robots 8 --runs 10
```

### Custom Configuration

Use a custom configuration file:

```bash
python main.py --config config/custom.yaml --num-robots 10
```

## Configuration

The system uses YAML configuration files. See `config/default.yaml` for available parameters:

- **Environment**: Area size, obstacles, time step, simulation limits
- **Robot**: Velocity limits, collision radius, communication range, sensors
- **Simulation**: Number of robots, default strategy, benchmark settings
- **Visualization**: Animation settings, plot saving options

## Architecture

### Core Components

- **Robot**: Individual robot model with movement, sensing, and collision detection
- **MultiRobotCoordination**: Main coordination system with multiple strategies
- **PathPlanner**: A* path planning with obstacle avoidance
- **TaskAssignment**: Hungarian algorithm for optimal task assignment
- **MultiRobotVisualizer**: Real-time visualization system
- **PerformanceEvaluator**: Comprehensive performance evaluation

### Coordination Strategies

1. **Centralized**: Central controller plans paths and coordinates all robots
2. **Distributed**: Each robot makes local decisions based on sensor data
3. **Consensus**: Robots coordinate through consensus algorithms

## Evaluation Metrics

The system provides comprehensive evaluation metrics:

- **Success Rate**: Percentage of robots reaching their targets
- **Collision Count**: Number of collisions during simulation
- **Efficiency**: Robots reaching targets per unit time
- **Path Optimality**: Ratio of actual vs optimal path lengths
- **Formation Error**: Deviation from desired robot formation
- **Communication Overhead**: Communication load between robots

## Examples

### Running Different Strategies

```python
from src.coordination import MultiRobotCoordination, CoordinationStrategy
from src.robot import RobotConfig
from src.coordination import EnvironmentConfig

# Create configuration
env_config = EnvironmentConfig(area_size=(15.0, 15.0))
robot_config = RobotConfig(max_velocity=2.0)

# Centralized coordination
centralized = MultiRobotCoordination(
    num_robots=5,
    config=env_config,
    robot_config=robot_config,
    strategy=CoordinationStrategy.CENTRALIZED
)

# Run simulation
while centralized.update():
    pass

# Get performance metrics
metrics = centralized.get_performance_metrics()
print(f"Success rate: {metrics['success_rate']:.2%}")
```

### Custom Robot Configuration

```python
from src.robot import RobotConfig

# Custom robot parameters
robot_config = RobotConfig(
    max_velocity=3.0,
    max_acceleration=5.0,
    collision_radius=0.3,
    communication_range=8.0,
    sensor_range=5.0
)
```

## Testing

Run the test suite:

```bash
# Run all tests
python -m pytest tests/

# Run with coverage
python -m pytest tests/ --cov=src

# Run specific test file
python -m pytest tests/test_coordination.py -v
```

## Development

### Code Formatting

```bash
# Format code with black
black src/ tests/ main.py

# Lint with ruff
ruff check src/ tests/ main.py

# Type checking with mypy
mypy src/
```

### Pre-commit Hooks

```bash
# Install pre-commit hooks
pre-commit install

# Run hooks manually
pre-commit run --all-files
```

## Safety and Limitations

### Important Safety Notice

**THIS SOFTWARE IS FOR RESEARCH AND EDUCATIONAL PURPOSES ONLY**

- Do not use on real robots without expert review and safety measures
- No safety guarantees for real-world deployment
- Simulation results may not reflect real-world performance
- Always implement proper safety systems for hardware deployment

### Known Limitations

- Simplified robot dynamics (point mass model)
- Basic collision avoidance (no sophisticated path planning)
- Limited to 2D environments
- No consideration of robot capabilities or constraints
- Simplified communication model

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this code in your research, please cite:

```bibtex
@software{multi_robot_coordination,
  title={Multi-Robot Coordination System},
  author={Kryptologyst},
  year={2026},
  url={https://github.com/kryptologyst/Multi-Robot-Coordination-System}
}
```

## Acknowledgments

- Inspired by multi-robot coordination research
- Built with modern Python robotics practices
- Uses established algorithms (A*, Hungarian, consensus)

## Support

For questions and support:

- Create an issue on GitHub
- Check the documentation in `docs/`
- Review example configurations in `config/`
# Multi-Robot-Coordination-System
