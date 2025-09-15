#!/usr/bin/env python3
"""
POLARIS ML Framework Cleanup and Organization Script

This script organizes the project structure, removes unnecessary files,
and fixes common issues in the codebase.
"""

import os
import shutil
import sys
from pathlib import Path

def print_section(title):
    print(f"\n{'='*50}")
    print(f" {title}")
    print(f"{'='*50}")

def clean_cache_files():
    """Remove Python cache files and build artifacts"""
    print_section("CLEANING CACHE FILES")
    
    project_root = Path(__file__).parent.parent
    
    # Patterns to remove
    patterns_to_remove = [
        "**/__pycache__",
        "**/*.pyc", 
        "**/*.pyo",
        "**/*.egg-info",
        "**/build",
        "**/dist",
        "**/.pytest_cache"
    ]
    
    removed_count = 0
    
    for pattern in patterns_to_remove:
        for path in project_root.glob(pattern):
            if path.is_file():
                path.unlink()
                removed_count += 1
                print(f"  Removed file: {path}")
            elif path.is_dir():
                shutil.rmtree(path)
                removed_count += 1
                print(f"  Removed directory: {path}")
    
    print(f"✅ Removed {removed_count} cache/build files")

def organize_project_structure():
    """Create proper project directory structure"""
    print_section("ORGANIZING PROJECT STRUCTURE")
    
    project_root = Path(__file__).parent.parent
    
    # Required directories
    directories = [
        "docs",           # Documentation
        "examples",       # Example scripts
        "tests",          # Unit tests
        "tutorials",      # Step-by-step tutorials
        "data",           # Experimental data
        "models",         # Saved ML models
        "logs",           # Log files
        "config",         # Configuration files
        "assets",         # Images, media files
    ]
    
    for dir_name in directories:
        dir_path = project_root / dir_name
        if not dir_path.exists():
            dir_path.mkdir(parents=True)
            print(f"  Created directory: {dir_name}/")
        else:
            print(f"  Directory exists: {dir_name}/")
    
    print("✅ Project structure organized")

def organize_examples():
    """Organize example files into categories"""
    print_section("ORGANIZING EXAMPLES")
    
    project_root = Path(__file__).parent.parent
    examples_dir = project_root / "examples"
    
    # Create example categories
    example_categories = {
        "basic": "Basic functionality demonstrations",
        "advanced": "Advanced features and capabilities", 
        "tutorials": "Step-by-step learning examples",
        "validation": "Testing and validation scripts"
    }
    
    for category, description in example_categories.items():
        category_dir = examples_dir / category
        if not category_dir.exists():
            category_dir.mkdir(parents=True)
            print(f"  Created category: examples/{category}/ - {description}")
        
        # Create README for each category
        readme_path = category_dir / "README.md"
        if not readme_path.exists():
            with open(readme_path, 'w') as f:
                f.write(f"# {category.title()} Examples\n\n{description}\n\n")
                f.write("## Files in this directory:\n\n")
                f.write("- Add example descriptions here\n")
            print(f"  Created README: examples/{category}/README.md")
    
    # Move validation script to proper category
    validate_script = examples_dir / "validate_setup.py"
    validation_dir = examples_dir / "validation"
    if not validation_dir.exists():
        validation_dir.mkdir()
    
    if validate_script.exists():
        shutil.move(str(validate_script), str(validation_dir / "validate_setup.py"))
        print(f"  Moved: validate_setup.py → validation/")
    
    # Move demo to basic category
    demo_script = examples_dir / "simple_demo.py"
    basic_dir = examples_dir / "basic"
    if demo_script.exists():
        shutil.move(str(demo_script), str(basic_dir / "simple_demo.py"))
        print(f"  Moved: simple_demo.py → basic/")
    
    print("✅ Examples organized into categories")

def create_essential_config_files():
    """Create essential configuration files"""
    print_section("CREATING CONFIGURATION FILES")
    
    project_root = Path(__file__).parent.parent
    config_dir = project_root / "config"
    
    # Robot configuration template
    robot_config = {
        "default_robot": {
            "kinematics": {
                "link1": 75.0,
                "link2": 150.0, 
                "link3": 100.0,
                "link4": 175.0
            },
            "dynamics": {
                "link_masses": [0.3, 0.8, 0.5, 0.0],
                "max_joint_velocities": [120, 60, 60],
                "max_joint_torques": [25, 50, 35],
                "joint_friction": [0.02, 0.02, 0.02]
            }
        }
    }
    
    # Simulation configuration template
    simulation_config = {
        "pybullet": {
            "gui": True,
            "gravity": -9.81,
            "time_step": 0.00416666,  # 1/240
            "solver_iterations": 50,
            "realtime": True
        },
        "data_logging": {
            "enabled": True,
            "sample_rate": 100,
            "save_format": ["json", "csv"],
            "auto_backup": True
        }
    }
    
    # Write configuration files
    import json
    
    robot_config_path = config_dir / "robot_config.json"
    with open(robot_config_path, 'w') as f:
        json.dump(robot_config, f, indent=2)
    print(f"  Created: config/robot_config.json")
    
    sim_config_path = config_dir / "simulation_config.json"
    with open(sim_config_path, 'w') as f:
        json.dump(simulation_config, f, indent=2)
    print(f"  Created: config/simulation_config.json")
    
    print("✅ Configuration files created")

def create_gitignore():
    """Create comprehensive .gitignore file"""
    print_section("CREATING .GITIGNORE")
    
    project_root = Path(__file__).parent.parent
    gitignore_path = project_root / ".gitignore"
    
    gitignore_content = """# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg
MANIFEST

# Virtual environments
.env
.venv
env/
venv/
ENV/
env.bak/
venv.bak/

# IDEs
.vscode/
.idea/
*.swp
*.swo
*~

# Jupyter Notebook
.ipynb_checkpoints

# PyTorch
*.pt
*.pth

# Data files (keep structure, ignore large data)
data/*/
!data/README.md
!data/.gitkeep

# Logs
logs/*.log
*.log

# OS files
.DS_Store
.DS_Store?
._*
.Spotlight-V100
.Trashes
ehthumbs.db
Thumbs.db

# Temporary files
tmp/
temp/
*.tmp
*.temp

# PyBullet temporary files
*.urdf.tmp
/tmp/

# Model files (too large for git)
models/*.pth
models/*.pt
models/*.onnx
!models/README.md

# Experiment results
results/
experiments/
*.pkl

# Coverage reports
htmlcov/
.coverage
.coverage.*
coverage.xml
"""
    
    with open(gitignore_path, 'w') as f:
        f.write(gitignore_content)
    
    print(f"  Created: .gitignore")
    print("✅ Git ignore file created")

def create_readme_files():
    """Create README files for important directories"""
    print_section("CREATING README FILES")
    
    project_root = Path(__file__).parent.parent
    
    readme_configs = [
        {
            "path": "data/README.md",
            "title": "Data Directory",
            "content": """# Data Directory

This directory contains experimental data and results from robot simulations.

## Structure:
- `experiments/` - Raw experimental data
- `processed/` - Cleaned and processed datasets
- `calibration/` - Robot calibration data
- `validation/` - Model validation data

## File Formats:
- `.json` - Structured data with metadata
- `.csv` - Tabular data for analysis
- `.pkl` - Python pickle files for complex objects

## Usage:
Data files are automatically generated by running experiments.
Use the DataLogger class to collect and organize data.
"""
        },
        {
            "path": "models/README.md", 
            "title": "Models Directory",
            "content": """# Models Directory

This directory contains saved machine learning models and neural networks.

## Structure:
- `checkpoints/` - Training checkpoints
- `final/` - Final trained models
- `pretrained/` - Pre-trained base models

## File Types:
- `.pth` - PyTorch model files
- `.pt` - PyTorch script modules
- `.onnx` - Open Neural Network Exchange format

## Usage:
Models are saved automatically during training.
Load models using torch.load() or the model loading utilities.
"""
        },
        {
            "path": "tests/README.md",
            "title": "Tests Directory", 
            "content": """# Tests Directory

This directory contains unit tests and integration tests for the framework.

## Test Categories:
- `unit/` - Unit tests for individual components
- `integration/` - Integration tests for complete workflows
- `performance/` - Performance and benchmark tests

## Running Tests:
```bash
# Run all tests
python -m pytest tests/

# Run specific test category
python -m pytest tests/unit/
python -m pytest tests/integration/

# Run with coverage
python -m pytest tests/ --cov=polaris_ml
```
"""
        }
    ]
    
    for readme_config in readme_configs:
        readme_path = project_root / readme_config["path"]
        readme_path.parent.mkdir(parents=True, exist_ok=True)
        
        if not readme_path.exists():
            with open(readme_path, 'w') as f:
                f.write(f"# {readme_config['title']}\n\n")
                f.write(readme_config['content'])
            print(f"  Created: {readme_config['path']}")
    
    print("✅ README files created")

def update_requirements():
    """Update requirements.txt with current dependencies"""
    print_section("UPDATING REQUIREMENTS")
    
    project_root = Path(__file__).parent.parent
    requirements_path = project_root / "requirements.txt"
    
    requirements_content = """# Core Scientific Computing
numpy>=1.21.0
scipy>=1.8.0
matplotlib>=3.5.0
pandas>=1.4.0

# Machine Learning
torch>=2.0.0
torchvision>=0.15.0
torchaudio>=2.0.0

# Robotics and Simulation
pybullet>=3.2.5

# Visualization
seaborn>=0.11.0
plotly>=5.0.0

# Utilities
pyyaml>=6.0
tqdm>=4.64.0
psutil>=5.9.0

# Development and Testing
pytest>=7.0.0
pytest-cov>=4.0.0
black>=22.0.0
flake8>=5.0.0

# Optional ML libraries (uncomment if needed)
# gym>=0.21.0
# stable-baselines3>=1.6.0
# tensorboard>=2.10.0
# opencv-python>=4.6.0

# Optional ROS libraries (for Gazebo integration)
# rospy
# geometry_msgs  
# sensor_msgs
# std_msgs
"""
    
    with open(requirements_path, 'w') as f:
        f.write(requirements_content)
    
    print(f"  Updated: requirements.txt")
    print("✅ Requirements file updated")

def create_development_tools():
    """Create development and testing tools"""
    print_section("CREATING DEVELOPMENT TOOLS")
    
    project_root = Path(__file__).parent.parent
    
    # Create pytest configuration
    pytest_ini_path = project_root / "pytest.ini"
    pytest_config = """[tool:pytest]
testpaths = tests
python_files = test_*.py
python_classes = Test*
python_functions = test_*
addopts = 
    --verbose
    --tb=short
    --strict-markers
markers =
    unit: Unit tests
    integration: Integration tests
    slow: Slow tests (may take several minutes)
"""
    
    with open(pytest_ini_path, 'w') as f:
        f.write(pytest_config)
    print(f"  Created: pytest.ini")
    
    # Create simple test example
    test_dir = project_root / "tests" / "unit"
    test_dir.mkdir(parents=True, exist_ok=True)
    
    test_example_path = test_dir / "test_kinematics.py"
    if not test_example_path.exists():
        test_content = '''"""
Unit tests for kinematics module
"""
import pytest
import numpy as np
from polaris_ml.kinematics import FourBarKinematics, LinkageParameters

def test_linkage_parameters():
    """Test LinkageParameters creation"""
    params = LinkageParameters(
        link1=75.0, link2=150.0, link3=100.0, link4=175.0
    )
    assert params.link1 == 75.0
    assert params.link2 == 150.0
    assert params.link3 == 100.0
    assert params.link4 == 175.0

def test_fourbar_creation():
    """Test FourBarKinematics creation"""
    params = LinkageParameters(
        link1=75.0, link2=150.0, link3=100.0, link4=175.0
    )
    kinematics = FourBarKinematics(params)
    assert kinematics.params == params

def test_forward_kinematics():
    """Test forward kinematics calculation"""
    params = LinkageParameters(
        link1=75.0, link2=150.0, link3=100.0, link4=175.0
    )
    kinematics = FourBarKinematics(params)
    
    # Test valid configuration
    result = kinematics.forward_kinematics(0.0)
    assert 'valid' in result
    assert 'end_effector_pos' in result
    
    if result['valid']:
        assert len(result['end_effector_pos']) == 2  # [x, y]
'''
        
        with open(test_example_path, 'w') as f:
            f.write(test_content)
        print(f"  Created: tests/unit/test_kinematics.py")
    
    print("✅ Development tools created")

def main():
    """Run complete cleanup and organization"""
    print("POLARIS ML Framework - Cleanup and Organization")
    print("="*60)
    print("This script will organize and clean up the project structure.")
    
    try:
        clean_cache_files()
        organize_project_structure()
        organize_examples()
        create_essential_config_files()
        create_gitignore()
        create_readme_files()
        update_requirements()
        create_development_tools()
        
        print_section("CLEANUP COMPLETE")
        print("✅ Project has been cleaned up and organized!")
        print("\nNext steps:")
        print("1. Run: python examples/validation/validate_setup.py")
        print("2. Try: python examples/basic/simple_demo.py")
        print("3. Read: docs/SETUP_GUIDE.md for detailed instructions")
        print("4. Explore: examples/ directory for more demonstrations")
        
    except Exception as e:
        print(f"\n❌ Cleanup failed: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
