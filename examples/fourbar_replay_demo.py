"""
Fourbar Linkage Replay Demo
===========================

This demonstration shows how to create stunning visual replays of fourbar 
linkage motion with comprehensive telemetry data.

FEATURES DEMONSTRATED:
- Real-time 2D fourbar linkage animation
- End effector trail visualization with fading effects
- Live joint angle telemetry dashboard
- Performance metrics overlay
- Workspace boundary visualization
- Velocity vector indicators
- Professional video export (MP4/GIF)

Run this demo:
    python examples/fourbar_replay_demo.py
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import time
import math

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from polaris_ml.data_logger import DataLogger


def create_fourbar_demo_data():
    """
    Create realistic fourbar linkage demo data with various motion patterns.
    
    CUSTOMIZATION:
    Modify motion patterns:
    - Continuous rotation vs oscillation
    - Speed variations
    - Multi-phase operations
    - Collision scenarios
    """
    print("Creating fourbar linkage demo data...")
    
    # Initialize data logger
    logger = DataLogger("fourbar_demo", buffer_size=2000)
    logger.start_logging()
    
    # Fourbar parameters - realistic industrial robot arm
    link_lengths = [120, 300, 200, 280]  # mm - optimized for workspace
    L1, L2, L3, L4 = link_lengths
    
    # Demo phases with different motion characteristics
    phases = [
        {"name": "Startup", "duration": 3.0, "pattern": "ramp_up"},
        {"name": "Continuous Operation", "duration": 8.0, "pattern": "figure_eight"},
        {"name": "Precision Task", "duration": 4.0, "pattern": "precise_positioning"},
        {"name": "High Speed", "duration": 3.0, "pattern": "high_speed"},
        {"name": "Shutdown", "duration": 2.0, "pattern": "ramp_down"}
    ]
    
    dt = 0.02  # 50Hz data collection
    total_time = 0
    step = 0
    
    for phase in phases:
        print(f"  Phase: {phase['name']} ({phase['duration']}s)")
        phase_steps = int(phase['duration'] / dt)
        
        for i in range(phase_steps):
            t = total_time + i * dt
            phase_progress = i / phase_steps
            
            # Generate motion based on pattern
            if phase['pattern'] == 'ramp_up':
                # Gentle startup motion
                amplitude = phase_progress * 0.8
                θ1 = amplitude * np.sin(t * 0.5)
                θ2 = θ1 + amplitude * 0.3 * np.cos(t * 0.7)
                θ3 = amplitude * 0.6 * np.sin(t * 0.4)
                
            elif phase['pattern'] == 'figure_eight':
                # Complex figure-eight motion
                θ1 = 0.9 * np.sin(t * 0.8)
                θ2 = θ1 + 0.5 * np.sin(t * 1.6)  # Double frequency
                θ3 = 0.7 * np.cos(t * 0.6) * np.sin(t * 0.4)
                
            elif phase['pattern'] == 'precise_positioning':
                # Slow, precise movements with holds
                hold_time = 0.5
                move_time = 1.0
                cycle_time = hold_time + move_time
                cycle_progress = (t % cycle_time) / cycle_time
                
                if cycle_progress < hold_time / cycle_time:
                    # Hold position
                    θ1 = 0.4 * np.sin(2 * np.pi * (t // cycle_time))
                    θ2 = θ1 + 0.2
                    θ3 = 0.3 * np.cos(2 * np.pi * (t // cycle_time))
                else:
                    # Smooth transition
                    transition = (cycle_progress - hold_time/cycle_time) / (move_time/cycle_time)
                    smooth_factor = 0.5 * (1 - np.cos(np.pi * transition))
                    θ1 = 0.4 * np.sin(2 * np.pi * (t // cycle_time + smooth_factor))
                    θ2 = θ1 + 0.2 + 0.1 * smooth_factor
                    θ3 = 0.3 * np.cos(2 * np.pi * (t // cycle_time + smooth_factor))
                
            elif phase['pattern'] == 'high_speed':
                # High-speed continuous motion
                θ1 = 1.2 * np.sin(t * 2.0)
                θ2 = θ1 + 0.8 * np.cos(t * 2.5)
                θ3 = 0.9 * np.sin(t * 1.8)
                
            elif phase['pattern'] == 'ramp_down':
                # Gradual shutdown
                amplitude = (1 - phase_progress) * 0.6
                θ1 = amplitude * np.sin(t * 0.3)
                θ2 = θ1 + amplitude * 0.2 * np.cos(t * 0.4)
                θ3 = amplitude * 0.4 * np.sin(t * 0.2)
            
            # Calculate joint velocities (numerical derivative)
            velocity_factor = 1.0 if phase['pattern'] != 'high_speed' else 2.5
            ω1 = velocity_factor * 0.8 * np.cos(t * 0.8) if 'figure_eight' in phase['pattern'] else velocity_factor * 0.5 * np.cos(t * 0.5)
            ω2 = velocity_factor * 0.5 * np.cos(t * 1.6) if 'figure_eight' in phase['pattern'] else velocity_factor * 0.3 * np.cos(t * 0.7)
            ω3 = velocity_factor * 0.6 * (-np.sin(t * 0.6) * np.sin(t * 0.4) + np.cos(t * 0.6) * 0.4 * np.cos(t * 0.4)) if 'figure_eight' in phase['pattern'] else velocity_factor * 0.24 * np.cos(t * 0.4)
            
            joint_positions = [θ1, θ2, θ3]
            joint_velocities = [ω1, ω2, ω3]
            
            # Calculate joint torques (simplified dynamics)
            # τ = Iα + friction + gravity_compensation
            inertias = [0.05, 0.1, 0.08]  # kg⋅m²
            friction_coeffs = [0.02, 0.03, 0.025]
            
            joint_torques = []
            for j in range(3):
                # Simplified torque calculation
                inertial_torque = inertias[j] * joint_velocities[j] * 10  # Rough acceleration estimate
                friction_torque = friction_coeffs[j] * np.sign(joint_velocities[j]) * 5
                gravity_torque = 2 * np.sin(joint_positions[j])  # Simplified gravity
                
                total_torque = inertial_torque + friction_torque + gravity_torque
                joint_torques.append(total_torque)
            
            # Calculate end effector position using forward kinematics
            # Joint A (ground, origin)
            A = np.array([0.0, 0.0])
            
            # Joint B (end of crank)
            B = A + L1 * np.array([np.cos(θ1), np.sin(θ1)])
            
            # Joint D (other ground joint)
            D = np.array([L4, 0.0])
            
            # Joint C (end of rocker)
            C = D + L3 * np.array([np.cos(θ3), np.sin(θ3)])
            
            # End effector E (end of coupler from B)
            E = B + L2 * np.array([np.cos(θ2), np.sin(θ2)])
            
            # Calculate end effector velocity
            ee_vel_x = -L1 * ω1 * np.sin(θ1) - L2 * ω2 * np.sin(θ2)
            ee_vel_y = L1 * ω1 * np.cos(θ1) + L2 * ω2 * np.cos(θ2)
            
            # Performance metrics
            # Tracking error (simulated target following)
            target_x = 200 * np.cos(t * 0.3)
            target_y = 100 + 100 * np.sin(t * 0.3)
            tracking_error = np.sqrt((E[0] - target_x)**2 + (E[1] - target_y)**2)
            
            # Power consumption (simplified)
            mechanical_power = sum(abs(torque * velocity) for torque, velocity in zip(joint_torques, joint_velocities))
            electrical_efficiency = 0.85
            base_power = 15  # Idle power
            power_consumption = base_power + mechanical_power / electrical_efficiency
            
            # Control effort
            control_effort = np.sqrt(sum(t**2 for t in joint_torques))
            
            # Workspace utilization
            max_reach = L1 + L2
            current_reach = np.linalg.norm(E)
            workspace_utilization = current_reach / max_reach
            
            # Log comprehensive data
            logger.log_data("fourbar_robot", {
                'joint_positions': joint_positions,
                'joint_velocities': joint_velocities,
                'joint_torques': joint_torques,
                'end_effector_position': [E[0], E[1], 25.0],  # Z height constant
                'end_effector_velocity': [ee_vel_x, ee_vel_y, 0.0],
                'tracking_error': tracking_error,
                'power_consumption': power_consumption,
                'control_effort': control_effort,
                'workspace_utilization': workspace_utilization,
                'link_lengths': link_lengths,
                'joint_positions_all': [A.tolist(), B.tolist(), C.tolist(), D.tolist(), E.tolist()],
                'target_position': [target_x, target_y],
                'mechanical_power': mechanical_power
            }, metadata={
                'phase': phase['name'],
                'phase_progress': phase_progress,
                'simulation_step': step,
                'demo_version': '1.0',
                'link_configuration': 'industrial_arm',
                'control_mode': 'position_velocity'
            })
            
            step += 1
            time.sleep(0.001)  # Small delay to simulate real-time
        
        total_time += phase['duration']
    
    logger.stop_logging()
    print(f"✓ Demo data created: {len(logger.data_buffer)} data points over {total_time:.1f}s")
    
    return logger


def create_enhanced_fourbar_replay(logger: DataLogger):
    """
    Create an enhanced fourbar replay with professional styling.
    """
    print("\nCreating enhanced fourbar linkage replay...")
    
    # Create the replay with custom settings
    replay_file = logger.create_fourbar_replay(
        output_file="fourbar_enhanced_demo.mp4",
        fps=30,
        trail_length=200,
        show_workspace=True
    )
    
    return replay_file


def main():
    """Main demonstration function."""
    print("POLARIS ML - Fourbar Linkage Replay Demonstration")
    print("=" * 55)
    print()
    print("This demo creates a comprehensive fourbar linkage simulation")
    print("with realistic motion patterns and professional visualization.")
    print()
    
    # Create demo data
    logger = create_fourbar_demo_data()
    
    # Generate standard analysis report
    print("\nGenerating analysis report...")
    logger.generate_analysis_report()
    
    # Create enhanced fourbar replay
    replay_file = create_enhanced_fourbar_replay(logger)
    
    print(f"\n✓ Fourbar replay demonstration completed!")
    print(f"  Output directory: {logger.output_dir}")
    print(f"  Replay file: {replay_file}")
    print()
    print("Generated files:")
    print("  📊 analysis_report.png - Statistical analysis")
    print("  🎬 fourbar_enhanced_demo.mp4 - Animated replay")
    print("  📄 data_*.json/.csv/.pkl - Raw data files")
    print()
    print("Replay features:")
    print("  • Real-time 2D fourbar linkage animation")
    print("  • End effector trail with fading effects")
    print("  • Live joint angle telemetry dashboard")
    print("  • Performance metrics (power, tracking error)")
    print("  • Workspace boundary visualization")
    print("  • Velocity vector indicators")
    print("  • Multi-phase motion demonstration")
    print()
    print("🎯 Perfect for:")
    print("  - Research presentations")
    print("  - Algorithm validation")
    print("  - Performance analysis")
    print("  - Educational demonstrations")


if __name__ == "__main__":
    main()
