<!-- Use this file to provide workspace-specific custom instructions to Copilot. For more details, visit https://code.visualstudio.com/docs/copilot/copilot-customization#_use-a-githubcopilotinstructionsmd-file -->

# POLARIS ML Robotics Framework - Copilot Instructions

This project is a comprehensive robot simulation framework featuring:
- Fourbar linkage mechanism modeling and simulation
- Dual simulation backend support (Gazebo/ROS and PyBullet)
- PyTorch integration for machine learning tasks
- Modular architecture for easy customization

## Key Areas for Development:

### Kinematics & Dynamics
- Focus on fourbar linkage mathematical modeling
- Implement forward/inverse kinematics
- Add dynamics calculations with mass/inertia properties
- Support for different linkage configurations

### Simulation Backends
- Maintain compatibility between Gazebo and PyBullet
- Use abstract interfaces for simulation operations
- Implement physics parameter mapping between simulators

### Machine Learning Integration
- Support for reinforcement learning environments
- Neural network architectures for robot control
- Data collection and preprocessing utilities
- Training loop abstractions

## Code Generation Guidelines:
- Always include extensive docstrings and inline comments
- Provide examples of how to modify parameters
- Include mathematical formulations in comments
- Add configuration examples and usage patterns
