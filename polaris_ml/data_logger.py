"""
Advanced Data Logging System for POLARIS ML
============================================

This module provides comprehensive data collection, storage, and visualization
capabilities for robotic simulations and experiments.

CUSTOMIZATION INSTRUCTIONS:
---------------------------

1. DATA COLLECTION TYPES:
   Add custom data collectors:
   - Performance metrics (speed, accuracy, efficiency)
   - Sensor data (IMU, encoders, cameras)
   - Control signals (torques, voltages, currents)
   - Environment data (obstacles, terrain, lighting)

2. STORAGE FORMATS:
   Configure output formats:
   - CSV for Excel/MATLAB compatibility
   - HDF5 for large datasets
   - JSON for configuration data
   - Pickle for Python objects

3. VISUALIZATION OPTIONS:
   Customize plotting styles:
   - Real-time streaming plots
   - Static analysis reports
   - 3D trajectory visualizations
   - Performance comparison charts

4. EXPORT CAPABILITIES:
   Enable different export formats:
   - Video recordings (MP4, AVI)
   - Image sequences (PNG, JPEG)
   - LaTeX tables for papers
   - Web-based interactive plots
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle, Circle, Polygon
from matplotlib.lines import Line2D
import json
import csv
import time
import pickle
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
import threading
from queue import Queue
import math


@dataclass
class DataPoint:
    """
    Single data point with timestamp and metadata.
    
    CUSTOMIZATION:
    Add fields for your specific data types:
    - sensor_data: Dict[str, float] = field(default_factory=dict)
    - control_inputs: Dict[str, float] = field(default_factory=dict)
    - performance_metrics: Dict[str, float] = field(default_factory=dict)
    """
    timestamp: float
    robot_id: str
    data: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


class DataLogger:
    """
    Comprehensive data logging system with real-time capabilities.
    
    Features:
    - Multi-threaded data collection
    - Real-time visualization
    - Multiple export formats
    - Automatic backup and recovery
    - Performance optimization
    """
    
    def __init__(self, experiment_name: str = "robot_experiment", 
                 buffer_size: int = 10000, auto_save_interval: float = 30.0):
        """
        Initialize data logger.
        
        CUSTOMIZATION:
        Modify initialization parameters:
        - Increase buffer_size for longer experiments
        - Adjust auto_save_interval for data safety
        - Add custom storage directories
        """
        self.experiment_name = experiment_name
        self.buffer_size = buffer_size
        self.auto_save_interval = auto_save_interval
        
        # Data storage
        self.data_buffer: List[DataPoint] = []
        self.data_queue = Queue()
        self.is_logging = False
        self.start_time = time.time()
        
        # File management
        self.output_dir = Path(f"data/{experiment_name}_{int(time.time())}")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Threading for real-time logging
        self.logging_thread = None
        self.auto_save_thread = None
        
        # Visualization
        self.real_time_plots = {}
        self.plot_update_interval = 0.1  # seconds
        
        print(f"✓ Data logger initialized:")
        print(f"  - Experiment: {experiment_name}")
        print(f"  - Output directory: {self.output_dir}")
        print(f"  - Buffer size: {buffer_size}")
        print(f"  - Auto-save interval: {auto_save_interval}s")


    def start_logging(self):
        """
        Start real-time data logging.
        
        CUSTOMIZATION:
        Add initialization for custom data sources:
        - Connect to hardware sensors
        - Initialize communication protocols
        - Set up real-time data streams
        """
        if self.is_logging:
            print("⚠ Logging already active")
            return
            
        self.is_logging = True
        self.start_time = time.time()
        
        # Start logging thread
        self.logging_thread = threading.Thread(target=self._logging_worker, daemon=True)
        self.logging_thread.start()
        
        # Start auto-save thread
        self.auto_save_thread = threading.Thread(target=self._auto_save_worker, daemon=True)
        self.auto_save_thread.start()
        
        print("✓ Data logging started")


    def stop_logging(self):
        """Stop data logging and save all data."""
        if not self.is_logging:
            print("⚠ Logging not active")
            return
            
        self.is_logging = False
        
        # Wait for threads to finish
        if self.logging_thread:
            self.logging_thread.join(timeout=1.0)
        if self.auto_save_thread:
            self.auto_save_thread.join(timeout=1.0)
            
        # Final save
        self._save_buffer_to_disk()
        
        print("✓ Data logging stopped")
        print(f"  - Total data points: {len(self.data_buffer)}")
        print(f"  - Duration: {time.time() - self.start_time:.1f}s")


    def log_data(self, robot_id: str, data: Dict[str, Any], metadata: Optional[Dict[str, Any]] = None):
        """
        Log a single data point.
        
        CUSTOMIZATION EXAMPLES:
        
        # Joint state data
        logger.log_data("robot_1", {
            'joint_positions': [0.1, 0.2, 0.3],
            'joint_velocities': [0.0, 0.1, -0.1],
            'joint_torques': [1.0, 2.0, 1.5]
        })
        
        # End effector data
        logger.log_data("robot_1", {
            'end_effector_position': [0.5, 0.3, 0.2],
            'end_effector_velocity': [0.1, 0.0, 0.0],
            'contact_forces': [0.0, 0.0, 5.0]
        })
        
        # Performance metrics
        logger.log_data("robot_1", {
            'tracking_error': 0.05,
            'power_consumption': 125.0,
            'success_rate': 0.95
        }, metadata={'test_condition': 'high_speed'})
        """
        if not self.is_logging:
            return
            
        data_point = DataPoint(
            timestamp=time.time() - self.start_time,
            robot_id=robot_id,
            data=data.copy(),
            metadata=metadata or {}
        )
        
        # Add to queue for thread-safe processing
        self.data_queue.put(data_point)


    def _logging_worker(self):
        """Background thread for data processing."""
        while self.is_logging:
            try:
                # Process queued data points
                while not self.data_queue.empty():
                    data_point = self.data_queue.get_nowait()
                    self.data_buffer.append(data_point)
                    
                    # Maintain buffer size
                    if len(self.data_buffer) > self.buffer_size:
                        # Save oldest data and remove from buffer
                        self._save_overflow_data()
                        
                time.sleep(0.01)  # Small delay to prevent high CPU usage
                
            except Exception as e:
                print(f"⚠ Logging worker error: {e}")


    def _auto_save_worker(self):
        """Background thread for automatic saving."""
        while self.is_logging:
            time.sleep(self.auto_save_interval)
            if self.data_buffer:
                self._save_buffer_to_disk(backup=True)


    def _save_buffer_to_disk(self, backup: bool = False):
        """Save current buffer to disk."""
        if not self.data_buffer:
            return
            
        timestamp = int(time.time())
        suffix = "_backup" if backup else ""
        
        # Save as JSON (human readable)
        json_file = self.output_dir / f"data{suffix}_{timestamp}.json"
        self._save_as_json(json_file)
        
        # Save as CSV (Excel compatible)
        csv_file = self.output_dir / f"data{suffix}_{timestamp}.csv"
        self._save_as_csv(csv_file)
        
        # Save as pickle (Python native)
        pickle_file = self.output_dir / f"data{suffix}_{timestamp}.pkl"
        self._save_as_pickle(pickle_file)
        
        if not backup:
            print(f"✓ Data saved to {self.output_dir}")


    def _save_overflow_data(self):
        """Save and remove old data when buffer is full."""
        # Save oldest 10% of data
        overflow_size = len(self.data_buffer) // 10
        overflow_data = self.data_buffer[:overflow_size]
        
        # Save overflow data
        timestamp = int(time.time())
        overflow_file = self.output_dir / f"overflow_{timestamp}.pkl"
        with open(overflow_file, 'wb') as f:
            pickle.dump(overflow_data, f)
            
        # Remove from buffer
        self.data_buffer = self.data_buffer[overflow_size:]


    def _save_as_json(self, filename: Path):
        """Save data as JSON format."""
        json_data = []
        for dp in self.data_buffer:
            json_data.append({
                'timestamp': dp.timestamp,
                'robot_id': dp.robot_id,
                'data': dp.data,
                'metadata': dp.metadata
            })
            
        with open(filename, 'w') as f:
            json.dump(json_data, f, indent=2, default=str)


    def _save_as_csv(self, filename: Path):
        """Save data as CSV format (flattened structure)."""
        if not self.data_buffer:
            return
            
        # Flatten data structure for CSV
        flattened_data = []
        all_keys = set()
        
        for dp in self.data_buffer:
            row = {'timestamp': dp.timestamp, 'robot_id': dp.robot_id}
            
            # Flatten data dictionary
            for key, value in dp.data.items():
                if isinstance(value, (list, tuple)):
                    for i, v in enumerate(value):
                        flat_key = f"{key}_{i}"
                        row[flat_key] = v
                        all_keys.add(flat_key)
                else:
                    row[key] = value
                    all_keys.add(key)
                    
            # Add metadata
            for key, value in dp.metadata.items():
                meta_key = f"meta_{key}"
                row[meta_key] = value
                all_keys.add(meta_key)
                
            flattened_data.append(row)
        
        # Write CSV
        fieldnames = ['timestamp', 'robot_id'] + sorted(all_keys)
        with open(filename, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(flattened_data)


    def _save_as_pickle(self, filename: Path):
        """Save data as Python pickle format."""
        with open(filename, 'wb') as f:
            pickle.dump(self.data_buffer, f)


    def create_real_time_plot(self, plot_name: str, data_keys: List[str], 
                             plot_type: str = 'line', max_points: int = 1000):
        """
        Create a real-time updating plot.
        
        CUSTOMIZATION EXAMPLES:
        
        # Joint position plot
        logger.create_real_time_plot(
            'joint_positions', 
            ['joint_positions_0', 'joint_positions_1', 'joint_positions_2'],
            'line'
        )
        
        # End effector trajectory
        logger.create_real_time_plot(
            'ee_trajectory',
            ['end_effector_position_0', 'end_effector_position_1'],
            'scatter'
        )
        
        # Performance metrics
        logger.create_real_time_plot(
            'performance',
            ['tracking_error', 'power_consumption'],
            'line'
        )
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        plot_config = {
            'figure': fig,
            'axis': ax,
            'data_keys': data_keys,
            'plot_type': plot_type,
            'max_points': max_points,
            'lines': [],
            'data_x': [],
            'data_y': {key: [] for key in data_keys}
        }
        
        # Setup plot
        ax.set_title(f"Real-time: {plot_name}")
        ax.set_xlabel("Time (s)")
        ax.grid(True, alpha=0.3)
        
        # Create line objects for each data key
        colors = plt.cm.tab10(np.linspace(0, 1, len(data_keys)))
        for i, key in enumerate(data_keys):
            line, = ax.plot([], [], label=key, color=colors[i], linewidth=2)
            plot_config['lines'].append(line)
            
        ax.legend()
        
        self.real_time_plots[plot_name] = plot_config
        
        # Start animation
        ani = animation.FuncAnimation(
            fig, self._update_real_time_plot, fargs=(plot_name,),
            interval=int(self.plot_update_interval * 1000), 
            blit=False, cache_frame_data=False
        )
        
        plot_config['animation'] = ani
        plt.show()
        
        print(f"✓ Real-time plot created: {plot_name}")


    def _update_real_time_plot(self, frame, plot_name: str):
        """Update real-time plot with new data."""
        if plot_name not in self.real_time_plots:
            return
            
        config = self.real_time_plots[plot_name]
        ax = config['axis']
        
        # Extract latest data
        timestamps = []
        data_values = {key: [] for key in config['data_keys']}
        
        # Get recent data points
        recent_data = self.data_buffer[-config['max_points']:]
        
        for dp in recent_data:
            timestamps.append(dp.timestamp)
            
            for key in config['data_keys']:
                # Extract value from nested data structure
                value = self._extract_nested_value(dp.data, key)
                data_values[key].append(value if value is not None else 0)
        
        if not timestamps:
            return
            
        # Update line data
        for i, key in enumerate(config['data_keys']):
            line = config['lines'][i]
            line.set_data(timestamps, data_values[key])
        
        # Update axis limits
        if timestamps:
            ax.set_xlim(min(timestamps), max(timestamps))
            
            all_values = []
            for values in data_values.values():
                all_values.extend([v for v in values if v is not None])
                
            if all_values:
                margin = 0.1 * (max(all_values) - min(all_values))
                ax.set_ylim(min(all_values) - margin, max(all_values) + margin)
        
        return config['lines']


    def _extract_nested_value(self, data: Dict, key: str) -> Optional[float]:
        """Extract value from nested data structure using dot notation."""
        # Handle array indexing (e.g., 'joint_positions_0')
        if '_' in key:
            parts = key.rsplit('_', 1)
            if len(parts) == 2 and parts[1].isdigit():
                base_key, index_str = parts
                index = int(index_str)
                
                if base_key in data:
                    value = data[base_key]
                    if isinstance(value, (list, tuple)) and 0 <= index < len(value):
                        return float(value[index])
        
        # Direct key access
        if key in data:
            value = data[key]
            if isinstance(value, (int, float)):
                return float(value)
            elif isinstance(value, (list, tuple)) and len(value) > 0:
                return float(value[0])
        
        return None


    def generate_analysis_report(self, output_file: Optional[str] = None):
        """
        Generate comprehensive analysis report.
        
        CUSTOMIZATION:
        Add custom analysis functions:
        - Statistical analysis (mean, std, correlations)
        - Performance benchmarks
        - Failure analysis
        - Optimization recommendations
        """
        if not self.data_buffer:
            print("⚠ No data available for analysis")
            return
            
        print("Generating analysis report...")
        
        # Create analysis plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f"Analysis Report: {self.experiment_name}", fontsize=16)
        
        # Extract time series data
        timestamps = [dp.timestamp for dp in self.data_buffer]
        
        # Plot 1: Data collection rate
        ax1 = axes[0, 0]
        time_diffs = np.diff(timestamps)
        collection_rate = 1.0 / np.mean(time_diffs) if time_diffs.size > 0 else 0
        ax1.hist(time_diffs, bins=50, alpha=0.7, edgecolor='black')
        ax1.set_title(f"Data Collection Rate: {collection_rate:.1f} Hz")
        ax1.set_xlabel("Time between samples (s)")
        ax1.set_ylabel("Frequency")
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Data completeness
        ax2 = axes[0, 1]
        data_keys = set()
        for dp in self.data_buffer:
            data_keys.update(dp.data.keys())
        
        completeness = {}
        for key in data_keys:
            count = sum(1 for dp in self.data_buffer if key in dp.data)
            completeness[key] = count / len(self.data_buffer) * 100
            
        keys = list(completeness.keys())[:10]  # Show top 10
        values = [completeness[k] for k in keys]
        
        bars = ax2.barh(keys, values, alpha=0.7)
        ax2.set_title("Data Completeness")
        ax2.set_xlabel("Completeness (%)")
        ax2.grid(True, alpha=0.3)
        
        # Color bars based on completeness
        for bar, value in zip(bars, values):
            if value > 90:
                bar.set_color('green')
            elif value > 70:
                bar.set_color('orange')
            else:
                bar.set_color('red')
        
        # Plot 3: Example time series (first numeric data found)
        ax3 = axes[1, 0]
        numeric_data = None
        for key in data_keys:
            values = []
            for dp in self.data_buffer:
                if key in dp.data:
                    value = dp.data[key]
                    if isinstance(value, (int, float)):
                        values.append(value)
                    elif isinstance(value, (list, tuple)) and len(value) > 0:
                        if isinstance(value[0], (int, float)):
                            values.append(value[0])
                            
            if len(values) > 10:  # Need enough data points
                numeric_data = (key, values[:len(timestamps)])
                break
        
        if numeric_data:
            key, values = numeric_data
            ax3.plot(timestamps[:len(values)], values, linewidth=2)
            ax3.set_title(f"Sample Time Series: {key}")
            ax3.set_xlabel("Time (s)")
            ax3.set_ylabel(key)
            ax3.grid(True, alpha=0.3)
        else:
            ax3.text(0.5, 0.5, "No numeric time series data found", 
                    ha='center', va='center', transform=ax3.transAxes)
            ax3.set_title("Sample Time Series")
        
        # Plot 4: Summary statistics
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        stats_text = f"""
        Experiment Summary:
        
        • Duration: {timestamps[-1]:.1f} seconds
        • Data points: {len(self.data_buffer):,}
        • Average rate: {collection_rate:.1f} Hz
        • Data types: {len(data_keys)}
        • Output directory: {self.output_dir.name}
        
        Top Data Keys:
        {chr(10).join([f"• {k}: {completeness[k]:.1f}%" for k in sorted(completeness.keys(), key=completeness.get, reverse=True)[:5]])}
        """
        
        ax4.text(0.05, 0.95, stats_text, transform=ax4.transAxes, 
                fontsize=10, verticalalignment='top', fontfamily='monospace')
        
        plt.tight_layout()
        
        # Save report
        if output_file is None:
            output_file = self.output_dir / "analysis_report.png"
        
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✓ Analysis report saved: {output_file}")
        
        plt.show()
        
        return output_file


    def export_video_data(self, output_file: str = None, fps: int = 30):
        """
        Export data as video visualization.
        
        CUSTOMIZATION:
        Create custom video visualizations:
        - Robot animation sequences
        - Sensor data overlays
        - Performance metric dashboards
        - Multi-view comparisons
        """
        if not self.data_buffer:
            print("⚠ No data available for video export")
            return
            
        if output_file is None:
            output_file = self.output_dir / "data_visualization.mp4"
            
        print(f"Exporting video visualization to {output_file}...")
        
        # Create figure for animation
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Setup animation parameters
        timestamps = [dp.timestamp for dp in self.data_buffer]
        duration = timestamps[-1] if timestamps else 1.0
        total_frames = int(duration * fps)
        
        def animate_frame(frame):
            ax.clear()
            
            # Calculate current time
            current_time = frame / fps
            
            # Find data points near current time
            time_window = 1.0 / fps  # One frame worth of time
            relevant_data = [
                dp for dp in self.data_buffer 
                if abs(dp.timestamp - current_time) <= time_window
            ]
            
            if not relevant_data:
                ax.text(0.5, 0.5, f"Time: {current_time:.2f}s\nNo data", 
                       ha='center', va='center', transform=ax.transAxes, fontsize=16)
                return
            
            # Visualize data (customize this section)
            # Example: Show robot workspace and position
            dp = relevant_data[0]  # Use first relevant data point
            
            # Draw workspace boundary (example)
            workspace = Rectangle((-0.5, -0.5), 1.0, 1.0, 
                                fill=False, edgecolor='blue', linewidth=2)
            ax.add_patch(workspace)
            
            # Try to extract position data
            position = None
            if 'end_effector_position' in dp.data:
                pos_data = dp.data['end_effector_position']
                if isinstance(pos_data, (list, tuple)) and len(pos_data) >= 2:
                    position = pos_data[:2]
            elif 'position' in dp.data:
                pos_data = dp.data['position']
                if isinstance(pos_data, (list, tuple)) and len(pos_data) >= 2:
                    position = pos_data[:2]
            
            if position:
                # Draw robot position
                robot_dot = Circle(position, 0.02, color='red', zorder=10)
                ax.add_patch(robot_dot)
                
                # Draw trail (last few positions)
                trail_length = 50
                trail_data = self.data_buffer[max(0, len(self.data_buffer)-trail_length):frame+1]
                trail_x, trail_y = [], []
                
                for tdp in trail_data:
                    if 'end_effector_position' in tdp.data:
                        tpos = tdp.data['end_effector_position']
                        if isinstance(tpos, (list, tuple)) and len(tpos) >= 2:
                            trail_x.append(tpos[0])
                            trail_y.append(tpos[1])
                
                if trail_x and trail_y:
                    ax.plot(trail_x, trail_y, 'r-', alpha=0.5, linewidth=1)
            
            # Setup plot
            ax.set_xlim(-0.6, 0.6)
            ax.set_ylim(-0.6, 0.6)
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)
            ax.set_title(f"Robot Visualization - Time: {current_time:.2f}s")
            ax.set_xlabel("X Position (m)")
            ax.set_ylabel("Y Position (m)")
            
            # Add data info
            info_text = f"Frame: {frame}/{total_frames}\nData points: {len(relevant_data)}"
            ax.text(0.02, 0.98, info_text, transform=ax.transAxes, 
                   verticalalignment='top', fontsize=10, 
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        
        # Create and save animation
        try:
            anim = animation.FuncAnimation(fig, animate_frame, frames=total_frames, 
                                         interval=1000/fps, repeat=False)
            
            # Save as MP4 (requires ffmpeg)
            Writer = animation.writers['ffmpeg']
            writer = Writer(fps=fps, metadata=dict(artist='POLARIS ML'), bitrate=1800)
            
            anim.save(output_file, writer=writer)
            print(f"✓ Video exported: {output_file}")
            
        except Exception as e:
            print(f"⚠ Video export failed: {e}")
            print("  Try installing ffmpeg: brew install ffmpeg")
            
            # Fallback: save as GIF
            gif_file = str(output_file).replace('.mp4', '.gif')
            try:
                anim.save(gif_file, writer='pillow', fps=fps//2)
                print(f"✓ GIF exported instead: {gif_file}")
            except Exception as e2:
                print(f"⚠ GIF export also failed: {e2}")
        
        plt.close(fig)


    def create_fourbar_replay(self, output_file: str = None, fps: int = 30, 
                             trail_length: int = 100, show_workspace: bool = True):
        """
        Create an animated replay of fourbar linkage movement with telemetry.
        
        FEATURES:
        - Real-time 2D fourbar linkage animation
        - End effector trail visualization
        - Live telemetry dashboard
        - Joint angle indicators
        - Workspace boundary display
        - Velocity vectors
        - Performance metrics overlay
        
        CUSTOMIZATION:
        Add custom visualization elements:
        - Force vectors at joints
        - Stress/strain color coding
        - Multiple linkage configurations
        - 3D perspective views
        - Collision detection highlights
        
        Example:
            logger.create_fourbar_replay(
                'robot_motion.mp4',
                fps=60,
                trail_length=200,
                show_workspace=True
            )
        """
        if not self.data_buffer:
            print("⚠ No data available for fourbar replay")
            return
            
        if output_file is None:
            output_file = self.output_dir / "fourbar_replay.mp4"
            
        print(f"Creating fourbar linkage replay: {output_file}")
        print("Features: 2D animation + telemetry dashboard + trails")
        
        # Setup figure with subplots
        fig = plt.figure(figsize=(16, 10))
        
        # Main animation area (left side)
        ax_main = plt.subplot2grid((3, 3), (0, 0), colspan=2, rowspan=3)
        
        # Telemetry panels (right side)
        ax_joints = plt.subplot2grid((3, 3), (0, 2))
        ax_metrics = plt.subplot2grid((3, 3), (1, 2))
        ax_trajectory = plt.subplot2grid((3, 3), (2, 2))
        
        # Animation parameters
        timestamps = [dp.timestamp for dp in self.data_buffer]
        duration = timestamps[-1] if timestamps else 1.0
        total_frames = int(duration * fps)
        
        # Data extraction and preparation
        def extract_fourbar_data(data_point):
            """Extract fourbar linkage data from a data point."""
            data = data_point.data
            
            # Try to extract joint positions (in radians)
            joint_positions = None
            if 'joint_positions' in data:
                joint_positions = data['joint_positions']
            elif 'joint_angles' in data:
                joint_positions = data['joint_angles']
            
            # Try to extract link lengths
            link_lengths = [100, 200, 150, 250]  # Default mm
            if 'link_lengths' in data:
                link_lengths = data['link_lengths']
            elif hasattr(data_point, 'metadata') and 'link_lengths' in data_point.metadata:
                link_lengths = data_point.metadata['link_lengths']
            
            # Calculate linkage positions if we have joint data
            linkage_points = None
            if joint_positions and len(joint_positions) >= 3:
                linkage_points = self._calculate_linkage_positions(joint_positions, link_lengths)
            
            # Extract other metrics
            end_effector_pos = data.get('end_effector_position', [0, 0])
            joint_velocities = data.get('joint_velocities', [0, 0, 0])
            tracking_error = data.get('tracking_error', 0)
            power_consumption = data.get('power_consumption', 0)
            
            return {
                'joint_positions': joint_positions,
                'joint_velocities': joint_velocities,
                'linkage_points': linkage_points,
                'end_effector_pos': end_effector_pos[:2] if end_effector_pos else [0, 0],
                'tracking_error': tracking_error,
                'power_consumption': power_consumption,
                'link_lengths': link_lengths
            }
        
        # Pre-calculate all fourbar data
        fourbar_data = [extract_fourbar_data(dp) for dp in self.data_buffer]
        
        # Initialize trail storage
        ee_trail_x, ee_trail_y = [], []
        
        def animate_fourbar(frame):
            """Animate single frame of fourbar linkage."""
            # Clear all axes
            ax_main.clear()
            ax_joints.clear()
            ax_metrics.clear()
            ax_trajectory.clear()
            
            # Calculate current time and data index
            current_time = frame / fps
            data_index = min(frame, len(fourbar_data) - 1)
            current_data = fourbar_data[data_index]
            
            # === MAIN LINKAGE ANIMATION ===
            ax_main.set_title(f"Fourbar Linkage Animation - Time: {current_time:.2f}s", fontsize=14, fontweight='bold')
            
            # Draw workspace boundary if requested
            if show_workspace and current_data['linkage_points']:
                # Calculate approximate workspace
                L1, L2, L3, L4 = current_data['link_lengths']
                max_reach = L1 + L2
                min_reach = abs(L2 - L1)
                
                # Draw workspace circles
                workspace_outer = plt.Circle((0, 0), max_reach, fill=False, 
                                           color='lightblue', linestyle='--', alpha=0.5, linewidth=2)
                workspace_inner = plt.Circle((L4, 0), abs(L3 - L1), fill=False, 
                                           color='lightblue', linestyle='--', alpha=0.5, linewidth=2)
                ax_main.add_patch(workspace_outer)
                ax_main.add_patch(workspace_inner)
            
            # Draw ground link (fixed base)
            if current_data['linkage_points']:
                ground_length = current_data['link_lengths'][3]
                ax_main.plot([0, ground_length], [0, 0], 'k-', linewidth=8, alpha=0.7, label='Ground Link')
                
                # Draw joint pins at ground points
                ax_main.plot(0, 0, 'ko', markersize=12, markerfacecolor='red', markeredgecolor='black', linewidth=2)
                ax_main.plot(ground_length, 0, 'ko', markersize=12, markerfacecolor='red', markeredgecolor='black', linewidth=2)
            
            # Draw linkage mechanism
            if current_data['linkage_points']:
                points = current_data['linkage_points']
                
                # Link colors and styles
                link_colors = ['red', 'green', 'blue']
                link_widths = [6, 4, 4]
                link_labels = ['Crank (Link 1)', 'Coupler (Link 2)', 'Rocker (Link 3)']
                
                # Draw links
                for i in range(3):
                    if i < len(points) - 1:
                        x_coords = [points[i][0], points[i+1][0]]
                        y_coords = [points[i][1], points[i+1][1]]
                        ax_main.plot(x_coords, y_coords, color=link_colors[i], 
                                   linewidth=link_widths[i], alpha=0.8, label=link_labels[i])
                
                # Draw joint connections
                for i, point in enumerate(points):
                    if i == 0:  # Crank center
                        marker_color = 'red'
                        size = 10
                    elif i == len(points) - 1:  # End effector
                        marker_color = 'purple'
                        size = 12
                    else:  # Internal joints
                        marker_color = 'orange'
                        size = 8
                        
                    ax_main.plot(point[0], point[1], 'o', color=marker_color, 
                               markersize=size, markeredgecolor='black', linewidth=1.5)
                
                # Draw velocity vectors if available
                if current_data['joint_velocities']:
                    velocities = current_data['joint_velocities']
                    for i, (point, vel) in enumerate(zip(points[:-1], velocities)):
                        if abs(vel) > 0.01:  # Only show significant velocities
                            # Calculate velocity vector direction
                            vector_length = abs(vel) * 50  # Scale factor
                            # For rotational joints, velocity is perpendicular to radius
                            if i == 0:  # Crank
                                angle = current_data['joint_positions'][0] + math.pi/2
                            else:
                                angle = math.atan2(point[1], point[0]) + math.pi/2
                            
                            vec_x = vector_length * math.cos(angle)
                            vec_y = vector_length * math.sin(angle)
                            
                            ax_main.arrow(point[0], point[1], vec_x, vec_y, 
                                        head_width=10, head_length=15, 
                                        fc='cyan', ec='blue', alpha=0.7)
            
            # Update and draw end effector trail
            if current_data['end_effector_pos']:
                ee_pos = current_data['end_effector_pos']
                ee_trail_x.append(ee_pos[0])
                ee_trail_y.append(ee_pos[1])
                
                # Limit trail length
                if len(ee_trail_x) > trail_length:
                    ee_trail_x.pop(0)
                    ee_trail_y.pop(0)
                
                # Draw trail with fading effect
                if len(ee_trail_x) > 1:
                    for i in range(1, len(ee_trail_x)):
                        alpha = i / len(ee_trail_x)  # Fade from old to new
                        ax_main.plot([ee_trail_x[i-1], ee_trail_x[i]], 
                                   [ee_trail_y[i-1], ee_trail_y[i]], 
                                   'purple', alpha=alpha, linewidth=2)
                
                # Current end effector position
                ax_main.plot(ee_pos[0], ee_pos[1], 'o', color='purple', 
                           markersize=10, markeredgecolor='white', linewidth=2, 
                           label='End Effector')
            
            # Setup main plot
            if current_data['linkage_points']:
                # Auto-scale based on linkage size
                max_coord = max([abs(p[0]) for p in current_data['linkage_points']] + 
                              [abs(p[1]) for p in current_data['linkage_points']] + 
                              [current_data['link_lengths'][3]])
                margin = max_coord * 0.2
                ax_main.set_xlim(-margin, max_coord + margin)
                ax_main.set_ylim(-margin, max_coord + margin)
            else:
                ax_main.set_xlim(-300, 300)
                ax_main.set_ylim(-200, 200)
            
            ax_main.set_aspect('equal')
            ax_main.grid(True, alpha=0.3)
            ax_main.set_xlabel('X Position (mm)', fontsize=12)
            ax_main.set_ylabel('Y Position (mm)', fontsize=12)
            ax_main.legend(loc='upper right', fontsize=10)
            
            # === JOINT ANGLES TELEMETRY ===
            ax_joints.set_title('Joint Angles', fontsize=12, fontweight='bold')
            if current_data['joint_positions']:
                joint_names = ['θ₁ (Crank)', 'θ₂ (Coupler)', 'θ₃ (Rocker)']
                angles_deg = [math.degrees(angle) for angle in current_data['joint_positions']]
                
                bars = ax_joints.barh(joint_names, angles_deg, 
                                    color=['red', 'green', 'blue'], alpha=0.7)
                
                # Add angle values on bars
                for bar, angle in zip(bars, angles_deg):
                    width = bar.get_width()
                    ax_joints.text(width + (5 if width >= 0 else -15), bar.get_y() + bar.get_height()/2, 
                                 f'{angle:.1f}°', ha='left' if width >= 0 else 'right', va='center')
                
                ax_joints.set_xlim(-180, 180)
                ax_joints.set_xlabel('Angle (degrees)')
                ax_joints.grid(True, alpha=0.3)
                ax_joints.axvline(x=0, color='black', linestyle='-', alpha=0.5)
            else:
                ax_joints.text(0.5, 0.5, 'No joint data', ha='center', va='center', 
                             transform=ax_joints.transAxes, fontsize=12)
            
            # === PERFORMANCE METRICS ===
            ax_metrics.set_title('Performance Metrics', fontsize=12, fontweight='bold')
            
            metrics = []
            values = []
            colors = []
            
            if current_data['tracking_error'] is not None:
                metrics.append('Tracking Error')
                values.append(current_data['tracking_error'] * 1000)  # Convert to mm
                colors.append('red' if current_data['tracking_error'] > 0.05 else 'green')
            
            if current_data['power_consumption'] is not None:
                metrics.append('Power (W)')
                values.append(current_data['power_consumption'])
                colors.append('orange' if current_data['power_consumption'] > 100 else 'blue')
            
            if current_data['joint_velocities']:
                avg_velocity = np.mean([abs(v) for v in current_data['joint_velocities']])
                metrics.append('Avg Velocity')
                values.append(math.degrees(avg_velocity))  # deg/s
                colors.append('purple')
            
            if metrics:
                bars = ax_metrics.barh(metrics, values, color=colors, alpha=0.7)
                for bar, value in zip(bars, values):
                    width = bar.get_width()
                    unit = 'mm' if 'Error' in bar.get_y() else ('W' if 'Power' in str(bar.get_y()) else 'deg/s')
                    ax_metrics.text(width + max(values)*0.02, bar.get_y() + bar.get_height()/2, 
                                  f'{value:.1f} {unit}', ha='left', va='center', fontsize=10)
                ax_metrics.set_xlim(0, max(values) * 1.2 if values else 1)
            else:
                ax_metrics.text(0.5, 0.5, 'No metrics data', ha='center', va='center', 
                              transform=ax_metrics.transAxes, fontsize=12)
            
            ax_metrics.grid(True, alpha=0.3)
            
            # === END EFFECTOR TRAJECTORY ===
            ax_trajectory.set_title('EE Trajectory (Recent)', fontsize=12, fontweight='bold')
            
            if len(ee_trail_x) > 1:
                # Plot recent trajectory
                recent_points = min(50, len(ee_trail_x))
                recent_x = ee_trail_x[-recent_points:]
                recent_y = ee_trail_y[-recent_points:]
                
                # Color gradient for trajectory
                for i in range(1, len(recent_x)):
                    alpha = i / len(recent_x)
                    ax_trajectory.plot([recent_x[i-1], recent_x[i]], 
                                     [recent_y[i-1], recent_y[i]], 
                                     'blue', alpha=alpha, linewidth=2)
                
                # Current position
                ax_trajectory.plot(recent_x[-1], recent_y[-1], 'ro', markersize=8, 
                                 markeredgecolor='white', linewidth=2)
                
                # Auto-scale
                if recent_x and recent_y:
                    x_range = max(recent_x) - min(recent_x)
                    y_range = max(recent_y) - min(recent_y)
                    margin = max(x_range, y_range) * 0.1
                    
                    ax_trajectory.set_xlim(min(recent_x) - margin, max(recent_x) + margin)
                    ax_trajectory.set_ylim(min(recent_y) - margin, max(recent_y) + margin)
                
                ax_trajectory.set_aspect('equal')
                ax_trajectory.grid(True, alpha=0.3)
                ax_trajectory.set_xlabel('X (mm)')
                ax_trajectory.set_ylabel('Y (mm)')
            else:
                ax_trajectory.text(0.5, 0.5, 'Building trajectory...', ha='center', va='center', 
                                 transform=ax_trajectory.transAxes, fontsize=12)
            
            # Add frame counter
            fig.suptitle(f'POLARIS ML - Fourbar Linkage Replay (Frame {frame+1}/{total_frames})', 
                        fontsize=16, fontweight='bold')
            
            plt.tight_layout()
        
        # Create animation
        print("Generating animation frames...")
        anim = animation.FuncAnimation(fig, animate_fourbar, frames=total_frames, 
                                     interval=1000/fps, repeat=False, cache_frame_data=False)
        
        # Save animation
        try:
            if str(output_file).endswith('.mp4'):
                Writer = animation.writers['ffmpeg']
                writer = Writer(fps=fps, metadata=dict(artist='POLARIS ML', 
                                                     title='Fourbar Linkage Replay'), bitrate=2000)
                anim.save(output_file, writer=writer, progress_callback=lambda i, n: print(f"  Progress: {i/n*100:.1f}%"))
                print(f"✓ Fourbar replay saved as MP4: {output_file}")
                
            elif str(output_file).endswith('.gif'):
                anim.save(output_file, writer='pillow', fps=fps//2, 
                         progress_callback=lambda i, n: print(f"  Progress: {i/n*100:.1f}%"))
                print(f"✓ Fourbar replay saved as GIF: {output_file}")
                
            else:
                # Default to MP4
                mp4_file = str(output_file).replace('.', '_fourbar.') + '.mp4'
                Writer = animation.writers['ffmpeg']
                writer = Writer(fps=fps, metadata=dict(artist='POLARIS ML'), bitrate=2000)
                anim.save(mp4_file, writer=writer)
                print(f"✓ Fourbar replay saved: {mp4_file}")
                
        except Exception as e:
            print(f"⚠ Video export failed: {e}")
            print("  Trying GIF export as fallback...")
            
            try:
                gif_file = str(output_file).replace('.mp4', '.gif').replace('.avi', '.gif')
                anim.save(gif_file, writer='pillow', fps=fps//3)
                print(f"✓ Fourbar replay saved as GIF: {gif_file}")
            except Exception as e2:
                print(f"⚠ GIF export also failed: {e2}")
                print("  Try installing: brew install ffmpeg")
        
        plt.close(fig)
        return output_file
    
    
    def _calculate_linkage_positions(self, joint_angles: List[float], link_lengths: List[float]) -> List[Tuple[float, float]]:
        """
        Calculate 2D positions of fourbar linkage joints.
        
        Args:
            joint_angles: [θ1, θ2, θ3] in radians
            link_lengths: [L1, L2, L3, L4] in mm
            
        Returns:
            List of (x, y) positions for each joint
        """
        if len(joint_angles) < 3 or len(link_lengths) < 4:
            return [(0, 0), (100, 0), (200, 100), (250, 0)]  # Default positions
        
        θ1, θ2, θ3 = joint_angles[:3]
        L1, L2, L3, L4 = link_lengths[:4]
        
        # Joint positions
        # A: Ground joint (origin)
        A = (0.0, 0.0)
        
        # B: End of crank (Link 1)
        B = (L1 * math.cos(θ1), L1 * math.sin(θ1))
        
        # D: Other ground joint
        D = (L4, 0.0)
        
        # C: End of rocker (Link 3) - calculated from ground joint D
        C = (D[0] + L3 * math.cos(θ3), D[1] + L3 * math.sin(θ3))
        
        # End effector: end of coupler (Link 2) from point B
        # For a proper fourbar, point C should also be reachable from B via Link 2
        # But for visualization, we'll show the coupler extending from B
        E = (B[0] + L2 * math.cos(θ2), B[1] + L2 * math.sin(θ2))
        
        return [A, B, C, D, E]


    def create_live_fourbar_display(self, update_interval: float = 0.1):
        """
        Create a live updating fourbar linkage display during data collection.
        
        FEATURES:
        - Real-time linkage animation
        - Live telemetry streaming
        - Interactive controls
        - Data recording indicators
        
        Usage:
            logger.start_logging()
            logger.create_live_fourbar_display()
            # ... run robot simulation ...
            logger.stop_logging()
        """
        if not self.is_logging:
            print("⚠ Start logging first with logger.start_logging()")
            return
        
        print("Creating live fourbar display...")
        print("Close the plot window to stop the live display")
        
        # Setup interactive plot
        plt.ion()  # Interactive mode
        fig, (ax_main, ax_telemetry) = plt.subplots(1, 2, figsize=(16, 8))
        
        # Initialize empty plots
        linkage_lines = []
        telemetry_lines = []
        ee_trail_x, ee_trail_y = [], []
        
        def update_display():
            """Update the live display with latest data."""
            if not self.data_buffer:
                return
            
            # Get latest data
            latest_data = self.data_buffer[-1]
            data = latest_data.data
            
            # Clear axes
            ax_main.clear()
            ax_telemetry.clear()
            
            # Extract fourbar data
            joint_positions = data.get('joint_positions', [0, 0, 0])
            link_lengths = data.get('link_lengths', [100, 200, 150, 250])
            end_effector_pos = data.get('end_effector_position', [0, 0])
            
            # Calculate linkage positions
            if len(joint_positions) >= 3:
                points = self._calculate_linkage_positions(joint_positions, link_lengths)
                
                # Draw linkage
                colors = ['red', 'green', 'blue', 'black']
                for i in range(len(points) - 1):
                    ax_main.plot([points[i][0], points[i+1][0]], 
                               [points[i][1], points[i+1][1]], 
                               color=colors[i % len(colors)], linewidth=3)
                
                # Draw joints
                for point in points:
                    ax_main.plot(point[0], point[1], 'ko', markersize=8)
            
            # Update end effector trail
            if end_effector_pos:
                ee_trail_x.append(end_effector_pos[0])
                ee_trail_y.append(end_effector_pos[1])
                
                # Limit trail length
                if len(ee_trail_x) > 200:
                    ee_trail_x.pop(0)
                    ee_trail_y.pop(0)
                
                # Draw trail
                if len(ee_trail_x) > 1:
                    ax_main.plot(ee_trail_x, ee_trail_y, 'purple', alpha=0.5, linewidth=2)
                    ax_main.plot(ee_trail_x[-1], ee_trail_y[-1], 'ro', markersize=10)
            
            # Setup main plot
            ax_main.set_title('Live Fourbar Linkage', fontsize=14, fontweight='bold')
            ax_main.set_aspect('equal')
            ax_main.grid(True, alpha=0.3)
            ax_main.set_xlabel('X Position (mm)')
            ax_main.set_ylabel('Y Position (mm)')
            
            # Live telemetry
            ax_telemetry.set_title('Live Telemetry', fontsize=14, fontweight='bold')
            
            # Recent data for time series
            recent_count = min(100, len(self.data_buffer))
            recent_data = self.data_buffer[-recent_count:]
            
            if recent_data:
                times = [dp.timestamp for dp in recent_data]
                
                # Plot joint angles over time
                if all('joint_positions' in dp.data for dp in recent_data):
                    joint_angles = [[math.degrees(angle) for angle in dp.data['joint_positions'][:3]] 
                                  for dp in recent_data if len(dp.data.get('joint_positions', [])) >= 3]
                    
                    if joint_angles:
                        joint_angles = np.array(joint_angles)
                        ax_telemetry.plot(times[-len(joint_angles):], joint_angles[:, 0], 'r-', label='θ₁')
                        ax_telemetry.plot(times[-len(joint_angles):], joint_angles[:, 1], 'g-', label='θ₂')
                        ax_telemetry.plot(times[-len(joint_angles):], joint_angles[:, 2], 'b-', label='θ₃')
                        ax_telemetry.legend()
                        ax_telemetry.set_ylabel('Joint Angles (deg)')
                        ax_telemetry.set_xlabel('Time (s)')
                        ax_telemetry.grid(True, alpha=0.3)
            
            # Add status info
            status_text = f"Data Points: {len(self.data_buffer)}\nRate: {len(self.data_buffer)/(time.time()-self.start_time):.1f} Hz"
            ax_telemetry.text(0.02, 0.98, status_text, transform=ax_telemetry.transAxes, 
                            verticalalignment='top', fontsize=10, 
                            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.8))
            
            plt.tight_layout()
            plt.pause(update_interval)
        
        # Update loop
        try:
            while self.is_logging and plt.get_fignums():
                update_display()
                time.sleep(update_interval)
        except KeyboardInterrupt:
            print("\n⚠ Live display interrupted by user")
        finally:
            plt.ioff()
            plt.close(fig)
            print("✓ Live fourbar display closed")


    def load_data(self, data_file: str) -> List[DataPoint]:
        """
        Load previously saved data.
        
        CUSTOMIZATION:
        Add support for custom data formats:
        - Database connections (SQLite, PostgreSQL)
        - Cloud storage (AWS S3, Google Drive)
        - Streaming data sources (Kafka, MQTT)
        """
        data_file = Path(data_file)
        
        if not data_file.exists():
            raise FileNotFoundError(f"Data file not found: {data_file}")
        
        if data_file.suffix == '.pkl':
            with open(data_file, 'rb') as f:
                return pickle.load(f)
        elif data_file.suffix == '.json':
            with open(data_file, 'r') as f:
                json_data = json.load(f)
                return [
                    DataPoint(
                        timestamp=item['timestamp'],
                        robot_id=item['robot_id'],
                        data=item['data'],
                        metadata=item['metadata']
                    ) for item in json_data
                ]
        else:
            raise ValueError(f"Unsupported file format: {data_file.suffix}")


# Example usage and test functions
def test_data_logger():
    """Test the data logger with simulated robot data."""
    print("\n" + "="*60)
    print("TESTING DATA LOGGER")
    print("="*60)
    
    # Create logger
    logger = DataLogger("test_experiment", buffer_size=1000)
    
    # Start logging
    logger.start_logging()
    
    # Simulate robot data collection
    print("Simulating fourbar robot data collection...")
    
    # Fourbar linkage parameters
    link_lengths = [100, 200, 150, 250]  # mm
    
    for i in range(200):
        # Simulate fourbar robot motion
        t = i * 0.05  # 20Hz simulation
        
        # Joint angles with realistic fourbar motion
        θ1 = np.sin(t * 0.5) * 0.8  # Crank rotation
        θ2 = θ1 + np.sin(t * 0.3) * 0.3  # Coupler follows crank
        θ3 = np.cos(t * 0.4) * 0.6  # Rocker motion
        
        joint_positions = [θ1, θ2, θ3]
        
        joint_velocities = [
            np.cos(t * 0.5) * 0.4,
            np.cos(t * 0.3) * 0.15,
            -np.sin(t * 0.4) * 0.24
        ]
        
        # Calculate end effector position using fourbar kinematics
        L1, L2, L3, L4 = link_lengths
        ee_x = L1 * np.cos(θ1) + L2 * np.cos(θ2)
        ee_y = L1 * np.sin(θ1) + L2 * np.sin(θ2)
        
        # Add some realistic noise and dynamics
        tracking_error = abs(np.sin(t * 1.2)) * 0.05
        power_consumption = 30 + 40 * (np.sin(t * 0.8)**2) + 10 * abs(joint_velocities[0])
        
        # Log comprehensive fourbar data
        logger.log_data("fourbar_robot", {
            'joint_positions': joint_positions,
            'joint_velocities': joint_velocities,
            'joint_torques': [v * 10 for v in joint_velocities],  # Proportional torques
            'end_effector_position': [ee_x, ee_y, 20],  # Z height constant
            'tracking_error': tracking_error,
            'power_consumption': power_consumption,
            'link_lengths': link_lengths,
            'workspace_limits': [-300, 300, -200, 200],
            'control_mode': 'position_control'
        }, metadata={
            'test_phase': f"phase_{i//50 + 1}",
            'link_lengths': link_lengths,
            'simulation_step': i,
            'gravity': -9.81
        })
        
        # Simulate real-time data collection
        time.sleep(0.02)  # 50Hz collection rate
        
        # Print progress
        if i % 50 == 0:
            print(f"  Progress: {i/200*100:.0f}% - θ1={np.degrees(θ1):.1f}°")
    
    print("✓ Data collection complete")
    
    # Stop logging
    logger.stop_logging()
    
    # Generate standard analysis report
    print("\nGenerating analysis report...")
    logger.generate_analysis_report()
    
    # Create fourbar linkage replay!
    print("\nCreating fourbar linkage replay with telemetry...")
    replay_file = logger.create_fourbar_replay(
        output_file="fourbar_demo.mp4",
        fps=30,
        trail_length=150,
        show_workspace=True
    )
    
    print(f"\n✓ Fourbar replay created: {replay_file}")
    print("  Features included:")
    print("  - Real-time 2D linkage animation")
    print("  - End effector trail visualization")
    print("  - Live joint angle telemetry")
    print("  - Performance metrics dashboard")
    print("  - Workspace boundary display")
    print("  - Velocity vector indicators")
    
    return logger


def test_live_display():
    """Test the live fourbar display feature."""
    print("\n" + "="*60)
    print("TESTING LIVE FOURBAR DISPLAY")
    print("="*60)
    
    logger = DataLogger("live_test", buffer_size=500)
    logger.start_logging()
    
    # Start live display in background
    import threading
    
    def simulate_data():
        """Simulate robot data in background."""
        link_lengths = [80, 160, 120, 200]
        
        for i in range(300):
            t = i * 0.1
            
            # More dynamic motion for live demo
            θ1 = t * 0.5  # Continuous rotation
            θ2 = θ1 + np.sin(t * 2) * 0.4
            θ3 = np.cos(t * 1.5) * 0.7
            
            joint_positions = [θ1, θ2, θ3]
            joint_velocities = [0.5, np.cos(t * 2) * 0.8, -np.sin(t * 1.5) * 1.05]
            
            # End effector
            L1, L2 = link_lengths[:2]
            ee_x = L1 * np.cos(θ1) + L2 * np.cos(θ2)
            ee_y = L1 * np.sin(θ1) + L2 * np.sin(θ2)
            
            logger.log_data("live_robot", {
                'joint_positions': joint_positions,
                'joint_velocities': joint_velocities,
                'end_effector_position': [ee_x, ee_y, 15],
                'tracking_error': abs(np.sin(t * 3)) * 0.08,
                'power_consumption': 25 + 35 * abs(np.sin(t * 1.2)),
                'link_lengths': link_lengths
            })
            
            time.sleep(0.05)  # 20Hz
            
            if not logger.is_logging:
                break
    
    # Start simulation thread
    sim_thread = threading.Thread(target=simulate_data, daemon=True)
    sim_thread.start()
    
    # Start live display (blocks until window closed)
    logger.create_live_fourbar_display(update_interval=0.1)
    
    # Clean up
    logger.stop_logging()
    
    print("✓ Live display test completed!")


if __name__ == "__main__":
    print("POLARIS ML - Advanced Data Logger with Fourbar Visualization")
    print("=" * 65)
    
    # Run main test
    test_logger = test_data_logger()
    
    print(f"\n✓ All tests completed!")
    print(f"  Check output directory: {test_logger.output_dir}")
    print("\nTo test live display, uncomment and run:")
    print("  # test_live_display()")
    
    # Uncomment to test live display
    # test_live_display()
