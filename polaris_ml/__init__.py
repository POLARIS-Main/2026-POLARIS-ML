"""
POLARIS ML Robotics Framework
============================

A comprehensive framework for robot simulation and machine learning with fourbar linkage mechanisms.

This package provides:
- Kinematics and dynamics modeling for fourbar linkages
- Dual simulation support (Gazebo/ROS and PyBullet)  
- PyTorch integration for ML tasks
- Modular architecture for easy customization

Quick Start:
-----------
>>> from polaris_ml.robots import FourBarRobot
>>> from polaris_ml.simulation import PyBulletSimulator
>>> 
>>> robot = FourBarRobot()
>>> sim = PyBulletSimulator()
>>> sim.load_robot(robot)

Author: POLARIS ML Team
Version: 0.1.0
"""

__version__ = "0.1.0"
__author__ = "POLARIS ML Team"

# Import main components for easy access
from .robots import FourBarRobot
from .kinematics import FourBarKinematics
from .simulation import BaseSimulator, PyBulletSimulator

# Try to import ROS components if available
try:
    from .simulation import GazeboSimulator
    __all__ = ["FourBarRobot", "FourBarKinematics", "BaseSimulator", 
               "PyBulletSimulator", "GazeboSimulator"]
except ImportError:
    __all__ = ["FourBarRobot", "FourBarKinematics", "BaseSimulator", 
               "PyBulletSimulator"]
