"""
Simple Data Tracking and Visualization for POLARIS ML
=====================================================

A lightweight, reliable system for collecting and visualizing robot simulation data.
Works independently of PyBullet and provides multiple visualization options.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
import json
import csv
import time
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import threading
from queue import Queue


@dataclass
class RobotDataPoint:
    """Single timestamped data point from robot simulation."""
    timestamp: float
    robot_id: str
    joint_positions: List[float]
    joint_velocities: List[float] 
    joint_torques: List[float]
    end_effector_pos: List[float]
    metadata: Dict[str, Any]


class SimpleDataTracker:
    """
    Simple, reliable data tracking system for robot simulations.
    
    Features:
    - Real-time data collection
    - CSV and JSON export
    - Built-in visualization
    - No external dependencies beyond matplotlib
    """
    
    def __init__(self, experiment_name: str = "robot_test"):
        self.experiment_name = experiment_name
        self.data_points: List[RobotDataPoint] = []
        self.start_time = time.time()
        self.is_active = False
        
        # Create output directory
        timestamp = int(time.time())
        self.output_dir = Path(f"data/{experiment_name}_{timestamp}")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"✓ Data tracker initialized: {self.output_dir}")
    
    
    def start_tracking(self):
        """Start data collection."""
        self.is_active = True
        self.start_time = time.time()
        self.data_points.clear()
        print("✓ Data tracking started")
    
    
    def stop_tracking(self):
        """Stop data collection and save data."""
        self.is_active = False
        print(f"✓ Data tracking stopped ({len(self.data_points)} points collected)")
        return self.save_data()
    
    
    def record_data(self, robot_id: str, joint_positions: List[float], 
                   joint_velocities: List[float], joint_torques: List[float],
                   end_effector_pos: List[float], **metadata):
        """Record a single data point."""
        if not self.is_active:
            return
            
        data_point = RobotDataPoint(
            timestamp=time.time() - self.start_time,
            robot_id=robot_id,
            joint_positions=joint_positions.copy(),
            joint_velocities=joint_velocities.copy(),
            joint_torques=joint_torques.copy(),
            end_effector_pos=end_effector_pos.copy(),
            metadata=metadata
        )
        
        self.data_points.append(data_point)
    
    
    def save_data(self) -> Dict[str, str]:
        """Save collected data to files."""
        if not self.data_points:
            print("⚠ No data to save")
            return {}
        
        files_created = {}
        timestamp = int(time.time())
        
        # Save as CSV
        csv_file = self.output_dir / f"data_{timestamp}.csv"
        self._save_csv(csv_file)
        files_created['csv'] = str(csv_file)
        
        # Save as JSON
        json_file = self.output_dir / f"data_{timestamp}.json"
        self._save_json(json_file)
        files_created['json'] = str(json_file)
        
        print(f"✓ Data saved to {len(files_created)} files in {self.output_dir}")
        return files_created
    
    
    def _save_csv(self, filename: Path):
        """Save data as CSV file."""
        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Header
            writer.writerow([
                'timestamp', 'robot_id',
                'joint1_pos', 'joint2_pos', 'joint3_pos',
                'joint1_vel', 'joint2_vel', 'joint3_vel', 
                'joint1_torque', 'joint2_torque', 'joint3_torque',
                'ee_x', 'ee_y', 'ee_z',
                'metadata'
            ])
            
            # Data rows
            for dp in self.data_points:
                # Pad arrays to ensure consistent length
                pos = (dp.joint_positions + [0, 0, 0])[:3]
                vel = (dp.joint_velocities + [0, 0, 0])[:3]
                torque = (dp.joint_torques + [0, 0, 0])[:3]
                ee = (dp.end_effector_pos + [0, 0, 0])[:3]
                
                writer.writerow([
                    dp.timestamp, dp.robot_id,
                    pos[0], pos[1], pos[2],
                    vel[0], vel[1], vel[2],
                    torque[0], torque[1], torque[2],
                    ee[0], ee[1], ee[2],
                    json.dumps(dp.metadata)
                ])
    
    
    def _save_json(self, filename: Path):
        """Save data as JSON file."""
        json_data = []
        for dp in self.data_points:
            json_data.append({
                'timestamp': dp.timestamp,
                'robot_id': dp.robot_id,
                'joint_positions': dp.joint_positions,
                'joint_velocities': dp.joint_velocities,
                'joint_torques': dp.joint_torques,
                'end_effector_position': dp.end_effector_pos,
                'metadata': dp.metadata
            })
        
        with open(filename, 'w') as f:
            json.dump(json_data, f, indent=2)
    
    
    def plot_joint_data(self, save_plot: bool = True):
        """Create joint position/velocity plots."""
        if not self.data_points:
            print("⚠ No data to plot")
            return None
            
        timestamps = [dp.timestamp for dp in self.data_points]
        
        # Extract joint data
        joint_positions = np.array([dp.joint_positions for dp in self.data_points])
        joint_velocities = np.array([dp.joint_velocities for dp in self.data_points])
        
        # Ensure consistent dimensions
        max_joints = max(len(dp.joint_positions) for dp in self.data_points)
        if max_joints == 0:
            print("⚠ No joint data found")
            return None
        
        # Create subplots
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        fig.suptitle(f"Joint Data - {self.experiment_name}", fontsize=14)
        
        # Joint positions
        colors = ['red', 'green', 'blue', 'orange', 'purple']
        for i in range(min(max_joints, len(colors))):
            if joint_positions.shape[1] > i:
                positions = joint_positions[:, i] if joint_positions.ndim > 1 else joint_positions
                ax1.plot(timestamps, positions, color=colors[i], 
                        label=f'Joint {i+1}', linewidth=2)
        
        ax1.set_title("Joint Positions")
        ax1.set_xlabel("Time (s)")
        ax1.set_ylabel("Position (rad)")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Joint velocities
        for i in range(min(max_joints, len(colors))):
            if joint_velocities.shape[1] > i:
                velocities = joint_velocities[:, i] if joint_velocities.ndim > 1 else joint_velocities
                ax2.plot(timestamps, velocities, color=colors[i], 
                        label=f'Joint {i+1}', linewidth=2)
        
        ax2.set_title("Joint Velocities")
        ax2.set_xlabel("Time (s)")
        ax2.set_ylabel("Velocity (rad/s)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_plot:
            plot_file = self.output_dir / "joint_data_plot.png"
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            print(f"✓ Joint plot saved: {plot_file}")
        
        plt.show()
        return fig
    
    
    def plot_end_effector_trajectory(self, save_plot: bool = True):
        """Create end effector trajectory plot."""
        if not self.data_points:
            print("⚠ No data to plot")
            return None
        
        # Extract end effector positions
        ee_positions = [dp.end_effector_pos for dp in self.data_points if len(dp.end_effector_pos) >= 2]
        
        if not ee_positions:
            print("⚠ No end effector position data found")
            return None
        
        ee_array = np.array(ee_positions)
        timestamps = [dp.timestamp for dp in self.data_points[:len(ee_positions)]]
        
        # Create trajectory plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle(f"End Effector Trajectory - {self.experiment_name}", fontsize=14)
        
        # 2D trajectory
        x_pos = ee_array[:, 0]
        y_pos = ee_array[:, 1]
        
        # Color trajectory by time
        scatter = ax1.scatter(x_pos, y_pos, c=timestamps, cmap='viridis', s=10, alpha=0.7)
        ax1.plot(x_pos, y_pos, 'b-', alpha=0.3, linewidth=1)
        
        # Mark start and end
        ax1.plot(x_pos[0], y_pos[0], 'go', markersize=8, label='Start')
        ax1.plot(x_pos[-1], y_pos[-1], 'ro', markersize=8, label='End')
        
        ax1.set_title("2D Trajectory")
        ax1.set_xlabel("X Position (m)")
        ax1.set_ylabel("Y Position (m)")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_aspect('equal', adjustable='box')
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax1)
        cbar.set_label("Time (s)")
        
        # Position vs time
        ax2.plot(timestamps, x_pos, 'r-', label='X position', linewidth=2)
        ax2.plot(timestamps, y_pos, 'b-', label='Y position', linewidth=2)
        
        if ee_array.shape[1] > 2:  # Z position available
            z_pos = ee_array[:, 2] 
            ax2.plot(timestamps, z_pos, 'g-', label='Z position', linewidth=2)
        
        ax2.set_title("Position vs Time")
        ax2.set_xlabel("Time (s)")
        ax2.set_ylabel("Position (m)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_plot:
            plot_file = self.output_dir / "trajectory_plot.png"
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            print(f"✓ Trajectory plot saved: {plot_file}")
        
        plt.show()
        return fig
    
    
    def create_summary_report(self, save_report: bool = True):
        """Generate a comprehensive summary report."""
        if not self.data_points:
            print("⚠ No data for summary report")
            return None
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f"Summary Report - {self.experiment_name}", fontsize=16)
        
        timestamps = [dp.timestamp for dp in self.data_points]
        duration = timestamps[-1] if timestamps else 0
        
        # Data collection statistics
        ax1 = axes[0, 0]
        if len(timestamps) > 1:
            time_diffs = np.diff(timestamps)
            ax1.hist(time_diffs, bins=30, alpha=0.7, edgecolor='black')
            avg_rate = 1.0 / np.mean(time_diffs) if np.mean(time_diffs) > 0 else 0
            ax1.set_title(f"Data Collection Rate\nAverage: {avg_rate:.1f} Hz")
        else:
            ax1.text(0.5, 0.5, "Insufficient data", ha='center', va='center', transform=ax1.transAxes)
            ax1.set_title("Data Collection Rate")
        ax1.set_xlabel("Time between samples (s)")
        ax1.set_ylabel("Frequency")
        ax1.grid(True, alpha=0.3)
        
        # Joint range of motion
        ax2 = axes[0, 1]
        if self.data_points and len(self.data_points[0].joint_positions) > 0:
            joint_data = np.array([dp.joint_positions for dp in self.data_points])
            if joint_data.ndim > 1:
                joint_ranges = np.max(joint_data, axis=0) - np.min(joint_data, axis=0)
                joint_numbers = range(1, len(joint_ranges) + 1)
                bars = ax2.bar(joint_numbers, joint_ranges, alpha=0.7)
                ax2.set_title("Joint Range of Motion")
                ax2.set_xlabel("Joint Number")
                ax2.set_ylabel("Range (rad)")
                ax2.grid(True, alpha=0.3)
                
                # Color bars based on range
                max_range = np.max(joint_ranges) if len(joint_ranges) > 0 else 1
                for bar, range_val in zip(bars, joint_ranges):
                    normalized = range_val / max_range if max_range > 0 else 0
                    bar.set_color(plt.cm.viridis(normalized))
            else:
                ax2.text(0.5, 0.5, "No joint data", ha='center', va='center', transform=ax2.transAxes)
                ax2.set_title("Joint Range of Motion")
        
        # End effector workspace
        ax3 = axes[1, 0]
        ee_positions = [dp.end_effector_pos for dp in self.data_points if len(dp.end_effector_pos) >= 2]
        if ee_positions:
            ee_array = np.array(ee_positions)
            x_pos, y_pos = ee_array[:, 0], ee_array[:, 1]
            
            ax3.scatter(x_pos, y_pos, alpha=0.5, s=5)
            ax3.set_title("End Effector Workspace")
            ax3.set_xlabel("X Position (m)")
            ax3.set_ylabel("Y Position (m)")
            ax3.grid(True, alpha=0.3)
            ax3.set_aspect('equal', adjustable='box')
            
            # Add workspace boundary estimation
            x_margin = (np.max(x_pos) - np.min(x_pos)) * 0.1
            y_margin = (np.max(y_pos) - np.min(y_pos)) * 0.1
            workspace_rect = Rectangle(
                (np.min(x_pos) - x_margin, np.min(y_pos) - y_margin),
                np.max(x_pos) - np.min(x_pos) + 2*x_margin,
                np.max(y_pos) - np.min(y_pos) + 2*y_margin,
                fill=False, edgecolor='red', linewidth=2, linestyle='--'
            )
            ax3.add_patch(workspace_rect)
        else:
            ax3.text(0.5, 0.5, "No end effector data", ha='center', va='center', transform=ax3.transAxes)
            ax3.set_title("End Effector Workspace")
        
        # Summary statistics
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        stats_text = f"""
Experiment Summary

Duration: {duration:.2f} seconds
Data Points: {len(self.data_points):,}
Avg. Rate: {len(self.data_points)/duration if duration > 0 else 0:.1f} Hz

Joint Configuration:
• Joints tracked: {len(self.data_points[0].joint_positions) if self.data_points else 0}
• Position range: {np.max([dp.joint_positions for dp in self.data_points]) - np.min([dp.joint_positions for dp in self.data_points]):.3f} rad
  (if data available)

End Effector:
• Points recorded: {len(ee_positions)}
• Workspace area: {((np.max(x_pos) - np.min(x_pos)) * (np.max(y_pos) - np.min(y_pos))):.6f} m²
  (if data available)

Data Quality:
• Complete records: {len(self.data_points)}
• Export formats: CSV, JSON
• Plots generated: {3 if self.data_points else 0}
        """
        
        ax4.text(0.05, 0.95, stats_text, transform=ax4.transAxes,
                fontsize=10, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))
        
        plt.tight_layout()
        
        if save_report:
            report_file = self.output_dir / "summary_report.png"
            plt.savefig(report_file, dpi=300, bbox_inches='tight')
            print(f"✓ Summary report saved: {report_file}")
        
        plt.show()
        return fig


def test_simple_tracker():
    """Test the simple data tracker with simulated fourbar robot data."""
    print("\n" + "="*60)
    print("TESTING SIMPLE DATA TRACKER")
    print("="*60)
    
    # Create tracker
    tracker = SimpleDataTracker("fourbar_test")
    tracker.start_tracking()
    
    print("Simulating fourbar robot motion...")
    
    # Simulate fourbar linkage motion
    for i in range(200):
        t = i * 0.02  # 50Hz simulation
        
        # Joint 1 (crank) - continuous rotation
        theta1 = t * 0.5  # 0.5 rad/s
        
        # Calculate dependent joint angles for fourbar linkage
        # (Simplified - in reality these would come from kinematics)
        theta2 = 0.3 * np.sin(theta1) + 0.1  # Coupler angle
        theta3 = 0.4 * np.cos(theta1 * 0.8)  # Rocker angle
        
        # Joint positions, velocities, torques
        joint_positions = [theta1, theta2, theta3]
        joint_velocities = [
            0.5,  # Constant crank velocity
            0.3 * np.cos(theta1) * 0.5,  # Coupler velocity
            -0.4 * np.sin(theta1 * 0.8) * 0.8 * 0.5  # Rocker velocity
        ]
        joint_torques = [
            10.0 + 5.0 * np.sin(theta1 * 2),  # Varying crank torque
            2.0 * np.cos(theta2),  # Coupler torque
            3.0 * np.sin(theta3)   # Rocker torque
        ]
        
        # Calculate end effector position (simplified forward kinematics)
        L1, L2 = 0.1, 0.15  # Link lengths
        ee_x = L1 * np.cos(theta1) + L2 * np.cos(theta1 + theta2)
        ee_y = L1 * np.sin(theta1) + L2 * np.sin(theta1 + theta2)
        ee_z = 0.05  # Fixed height
        
        end_effector_pos = [ee_x, ee_y, ee_z]
        
        # Record data
        tracker.record_data(
            robot_id="fourbar_robot",
            joint_positions=joint_positions,
            joint_velocities=joint_velocities,
            joint_torques=joint_torques,
            end_effector_pos=end_effector_pos,
            simulation_step=i,
            phase="testing"
        )
        
        time.sleep(0.002)  # Small delay to simulate real-time
    
    print("Simulation complete, processing data...")
    
    # Stop tracking and save data
    files = tracker.stop_tracking()
    
    # Generate visualizations
    print("Creating visualizations...")
    tracker.plot_joint_data()
    tracker.plot_end_effector_trajectory()
    tracker.create_summary_report()
    
    print(f"\n✓ Test completed successfully!")
    print(f"  Files saved: {list(files.keys())}")
    print(f"  Output directory: {tracker.output_dir}")
    
    return tracker


if __name__ == "__main__":
    test_simple_tracker()
