from setuptools import setup, find_packages

setup(
    name="polaris-ml-robotics",
    version="0.1.0",
    description="Robot simulation framework with fourbar linkage for machine learning tasks",
    author="POLARIS ML Team",
    python_requires=">=3.8",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.21.0",
        "scipy>=1.8.0",
        "matplotlib>=3.5.0",
        "roboticstoolbox-python>=1.0.0",
        "spatialmath-python>=1.0.0",
        "pyyaml>=6.0",
    ],
    extras_require={
        "physics": ["pybullet>=3.2.5"],
        "ros": ["rospy", "geometry_msgs", "sensor_msgs", "std_msgs"],
        "rl": ["gym>=0.21.0", "stable-baselines3"],
        "logging": ["tensorboard"],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)
