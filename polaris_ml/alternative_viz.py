"""
Alternative Visualization Methods for POLARIS ML
===============================================

Multiple approaches to visualize robot simulations when PyBullet isn't available.
Includes mathematical simulation, matplotlib animations, and web-based solutions.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle, Circle, Polygon
import json
import time
from pathlib import Path
from typing import List, Dict, Any, Tuple
import webbrowser
import tempfile


class FourBarVisualizer:
    """
    Real-time visualization of fourbar linkage using matplotlib.
    Perfect for algorithm development and testing without PyBullet.
    """
    
    def __init__(self, link_lengths: List[float], figsize: Tuple[int, int] = (10, 8)):
        """
        Initialize fourbar visualizer.
        
        Args:
            link_lengths: [L1, L2, L3, L4] - crank, coupler, rocker, ground lengths
            figsize: Figure size for matplotlib
        """
        self.L1, self.L2, self.L3, self.L4 = link_lengths
        self.figsize = figsize
        
        # Validate fourbar configuration (Grashof condition)
        self._validate_configuration()
        
        # Setup figure
        self.fig, self.ax = plt.subplots(figsize=figsize)
        self.ax.set_aspect('equal')
        self.ax.grid(True, alpha=0.3)
        self.ax.set_title("Fourbar Linkage Visualization")
        
        # Initialize plot elements
        self.link_lines = []
        self.joint_circles = []
        self.trajectory_line, = self.ax.plot([], [], 'r-', alpha=0.5, linewidth=1, label='End effector trail')
        self.end_effector_point, = self.ax.plot([], [], 'ro', markersize=8, label='End effector')
        
        # Data storage for trajectory
        self.trajectory_x = []
        self.trajectory_y = []
        self.max_trail_length = 500
        
        # Setup workspace limits
        max_reach = self.L1 + self.L2 + max(self.L3, self.L4)
        self.ax.set_xlim(-max_reach * 1.2, max_reach * 1.2)
        self.ax.set_ylim(-max_reach * 1.2, max_reach * 1.2)
        
        # Initialize linkage lines
        for i in range(4):  # 4 links
            line, = self.ax.plot([], [], 'b-', linewidth=3, marker='o', markersize=6)
            self.link_lines.append(line)
        
        self.ax.legend()
        
        print(f"✓ Fourbar visualizer initialized")
        print(f"  Link lengths: {link_lengths}")
        print(f"  Configuration: {'Valid' if self._is_valid_config() else 'Invalid'}")
    
    
    def _validate_configuration(self):
        """Check if fourbar configuration is valid (Grashof condition)."""
        lengths = sorted([self.L1, self.L2, self.L3, self.L4])
        shortest, longest = lengths[0], lengths[3]
        sum_others = sum(lengths[1:3])
        
        if shortest + longest <= sum_others:
            print("✓ Valid Grashof configuration - continuous rotation possible")
        else:
            print("⚠ Non-Grashof configuration - limited motion range")
    
    
    def _is_valid_config(self) -> bool:
        """Return True if configuration allows valid solutions."""
        return (self.L1 + self.L4) <= (self.L2 + self.L3) and \
               abs(self.L2 - self.L3) <= (self.L1 + self.L4)
    
    
    def calculate_positions(self, theta1: float) -> Dict[str, Any]:
        """
        Calculate all joint positions and angles for given crank angle.
        
        Returns:
            Dictionary containing positions, angles, and validity
        """
        # Fixed joint positions
        A = np.array([0.0, 0.0])  # Ground joint 1
        B = np.array([self.L4, 0.0])  # Ground joint 2
        
        # Crank end position
        C = A + self.L1 * np.array([np.cos(theta1), np.sin(theta1)])
        
        # Solve for coupler-rocker intersection (point D)
        # Using law of cosines for triangle BCD
        try:
            # Distance BC
            BC = np.linalg.norm(C - B)
            
            # Check if solution exists
            if BC > (self.L2 + self.L3) or BC < abs(self.L2 - self.L3):
                return {'valid': False, 'reason': 'No solution exists'}
            
            # Angle of BC from horizontal
            gamma = np.arctan2(C[1] - B[1], C[0] - B[0])
            
            # Angle BCD using law of cosines
            cos_beta = (self.L2**2 + BC**2 - self.L3**2) / (2 * self.L2 * BC)
            cos_beta = np.clip(cos_beta, -1, 1)  # Ensure valid range
            beta = np.arccos(cos_beta)
            
            # Two possible solutions - choose based on configuration
            angle1 = gamma + beta
            angle2 = gamma - beta
            
            # Calculate possible D positions
            D1 = C + self.L2 * np.array([np.cos(angle1), np.sin(angle1)])
            D2 = C + self.L2 * np.array([np.cos(angle2), np.sin(angle2)])
            
            # Choose solution based on which gives correct L3 distance to B
            dist1 = np.linalg.norm(D1 - B)
            dist2 = np.linalg.norm(D2 - B)
            
            if abs(dist1 - self.L3) < abs(dist2 - self.L3):
                D = D1
                theta2 = angle1 - theta1  # Relative angle of coupler to crank
            else:
                D = D2
                theta2 = angle2 - theta1
            
            # Calculate rocker angle
            theta3 = np.arctan2(D[1] - B[1], D[0] - B[0])
            
            return {
                'valid': True,
                'positions': {'A': A, 'B': B, 'C': C, 'D': D},
                'angles': {'theta1': theta1, 'theta2': theta2, 'theta3': theta3},
                'end_effector': D  # End effector at point D
            }
            
        except Exception as e:
            return {'valid': False, 'reason': f'Calculation error: {e}'}
    
    
    def update_visualization(self, theta1: float):
        """Update the visualization for given crank angle."""
        result = self.calculate_positions(theta1)
        
        if not result['valid']:
            print(f"⚠ Invalid position for θ1={theta1:.2f}: {result.get('reason', 'Unknown')}")
            return
        
        positions = result['positions']
        A, B, C, D = positions['A'], positions['B'], positions['C'], positions['D']
        
        # Update link lines
        links = [
            (A, C),  # Crank (Link 1)
            (C, D),  # Coupler (Link 2)  
            (D, B),  # Rocker (Link 3)
            (B, A)   # Ground (Link 4)
        ]
        
        colors = ['red', 'green', 'blue', 'black']
        widths = [4, 3, 3, 2]
        
        for i, ((x1, y1), (x2, y2)) in enumerate(links):
            self.link_lines[i].set_data([x1, x2], [y1, y2])
            self.link_lines[i].set_color(colors[i])
            self.link_lines[i].set_linewidth(widths[i])
        
        # Update end effector position and trajectory
        ee_pos = result['end_effector']
        self.end_effector_point.set_data([ee_pos[0]], [ee_pos[1]])
        
        # Add to trajectory
        self.trajectory_x.append(ee_pos[0])
        self.trajectory_y.append(ee_pos[1])
        
        # Limit trajectory length
        if len(self.trajectory_x) > self.max_trail_length:
            self.trajectory_x = self.trajectory_x[-self.max_trail_length:]
            self.trajectory_y = self.trajectory_y[-self.max_trail_length:]
        
        self.trajectory_line.set_data(self.trajectory_x, self.trajectory_y)
        
        # Update title with current angles
        angles = result['angles']
        self.ax.set_title(f"Fourbar Linkage - θ1: {np.degrees(angles['theta1']):.1f}°, "
                         f"θ2: {np.degrees(angles['theta2']):.1f}°, "
                         f"θ3: {np.degrees(angles['theta3']):.1f}°")
        
        # Force redraw
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
    
    
    def animate_motion(self, duration: float = 10.0, angular_velocity: float = 1.0, save_animation: bool = False):
        """
        Animate the fourbar linkage motion.
        
        Args:
            duration: Animation duration in seconds
            angular_velocity: Crank angular velocity in rad/s
            save_animation: Whether to save as GIF
        """
        print(f"Starting animation for {duration}s at {angular_velocity} rad/s...")
        
        start_time = time.time()
        frame_count = 0
        
        if save_animation:
            frames = []
        
        try:
            while time.time() - start_time < duration:
                current_time = time.time() - start_time
                theta1 = current_time * angular_velocity
                
                self.update_visualization(theta1)
                
                if save_animation and frame_count % 5 == 0:  # Save every 5th frame
                    frames.append(self._capture_frame())
                
                frame_count += 1
                time.sleep(0.02)  # ~50 FPS
            
            if save_animation and frames:
                self._save_animation(frames)
                
        except KeyboardInterrupt:
            print("\n⚠ Animation interrupted by user")
        
        print(f"✓ Animation completed ({frame_count} frames)")
    
    
    def _capture_frame(self):
        """Capture current frame for animation saving."""
        # Convert plot to image array
        self.fig.canvas.draw()
        buf = np.frombuffer(self.fig.canvas.tostring_rgb(), dtype=np.uint8)
        buf = buf.reshape(self.fig.canvas.get_width_height()[::-1] + (3,))
        return buf
    
    
    def _save_animation(self, frames: List[np.ndarray], filename: str = None):
        """Save animation frames as GIF."""
        if filename is None:
            filename = f"fourbar_animation_{int(time.time())}.gif"
        
        try:
            import imageio
            imageio.mimsave(filename, frames, duration=0.04)  # 25 FPS
            print(f"✓ Animation saved: {filename}")
        except ImportError:
            print("⚠ imageio not available for GIF export")
            print("  Install with: pip install imageio")
    
    
    def workspace_analysis(self, num_points: int = 360):
        """
        Analyze and visualize the workspace of the fourbar linkage.
        
        Args:
            num_points: Number of crank angles to sample
        """
        print("Analyzing workspace...")
        
        # Clear previous trajectory
        self.trajectory_x.clear()
        self.trajectory_y.clear()
        
        valid_positions = []
        invalid_count = 0
        
        for i in range(num_points):
            theta1 = 2 * np.pi * i / num_points
            result = self.calculate_positions(theta1)
            
            if result['valid']:
                ee_pos = result['end_effector']
                valid_positions.append(ee_pos)
                self.trajectory_x.append(ee_pos[0])
                self.trajectory_y.append(ee_pos[1])
            else:
                invalid_count += 1
        
        # Update visualization with complete workspace
        self.trajectory_line.set_data(self.trajectory_x, self.trajectory_y)
        self.trajectory_line.set_color('blue')
        self.trajectory_line.set_linewidth(2)
        
        # Calculate workspace properties
        if valid_positions:
            positions_array = np.array(valid_positions)
            workspace_area = self._calculate_workspace_area(positions_array)
            
            x_range = np.max(positions_array[:, 0]) - np.min(positions_array[:, 0])
            y_range = np.max(positions_array[:, 1]) - np.min(positions_array[:, 1])
            
            print(f"✓ Workspace analysis complete:")
            print(f"  Valid positions: {len(valid_positions)}/{num_points}")
            print(f"  Invalid positions: {invalid_count}")
            print(f"  X range: {x_range:.3f} m")
            print(f"  Y range: {y_range:.3f} m")
            print(f"  Approximate area: {workspace_area:.6f} m²")
        
        self.ax.set_title("Fourbar Linkage Workspace")
        self.fig.canvas.draw()
        
        return valid_positions
    
    
    def _calculate_workspace_area(self, positions: np.ndarray) -> float:
        """Calculate approximate workspace area using convex hull."""
        try:
            from scipy.spatial import ConvexHull
            hull = ConvexHull(positions)
            return hull.volume  # In 2D, volume is area
        except ImportError:
            # Fallback: approximate as bounding rectangle
            x_range = np.max(positions[:, 0]) - np.min(positions[:, 0])
            y_range = np.max(positions[:, 1]) - np.min(positions[:, 1])
            return x_range * y_range * 0.7  # Rough approximation


class WebBasedVisualizer:
    """
    Create interactive web-based visualizations using HTML/JavaScript.
    Great for sharing results and creating interactive demos.
    """
    
    def __init__(self, experiment_name: str = "robot_simulation"):
        self.experiment_name = experiment_name
        self.data_points = []
    
    
    def add_data_point(self, timestamp: float, joint_angles: List[float], 
                      end_effector_pos: List[float], **metadata):
        """Add a data point for visualization."""
        self.data_points.append({
            'timestamp': timestamp,
            'joint_angles': joint_angles,
            'end_effector_pos': end_effector_pos,
            'metadata': metadata
        })
    
    
    def create_interactive_plot(self, output_file: str = None):
        """Create an interactive HTML plot."""
        if output_file is None:
            output_file = f"{self.experiment_name}_interactive.html"
        
        if not self.data_points:
            print("⚠ No data points to visualize")
            return None
        
        # Extract data for plotting
        timestamps = [dp['timestamp'] for dp in self.data_points]
        ee_x = [dp['end_effector_pos'][0] for dp in self.data_points if len(dp['end_effector_pos']) > 0]
        ee_y = [dp['end_effector_pos'][1] for dp in self.data_points if len(dp['end_effector_pos']) > 1]
        
        # Create HTML content
        html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>{self.experiment_name} - Interactive Visualization</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        .plot-container {{ width: 100%; height: 500px; margin: 20px 0; }}
        .info-panel {{ background: #f0f0f0; padding: 15px; border-radius: 5px; margin: 10px 0; }}
    </style>
</head>
<body>
    <h1>{self.experiment_name} - Interactive Results</h1>
    
    <div class="info-panel">
        <h3>Experiment Summary</h3>
        <p><strong>Duration:</strong> {timestamps[-1]:.2f} seconds</p>
        <p><strong>Data Points:</strong> {len(self.data_points)}</p>
        <p><strong>Average Rate:</strong> {len(self.data_points)/timestamps[-1] if timestamps[-1] > 0 else 0:.1f} Hz</p>
    </div>
    
    <div id="trajectory-plot" class="plot-container"></div>
    <div id="time-series-plot" class="plot-container"></div>
    
    <script>
        // Trajectory plot
        var trajectoryData = [{{
            x: {ee_x},
            y: {ee_y},
            mode: 'lines+markers',
            type: 'scatter',
            name: 'End Effector Trajectory',
            line: {{color: 'blue', width: 2}},
            marker: {{size: 4, color: 'red'}}
        }}];
        
        var trajectoryLayout = {{
            title: 'End Effector Trajectory',
            xaxis: {{title: 'X Position (m)'}},
            yaxis: {{title: 'Y Position (m)'}},
            hovermode: 'closest'
        }};
        
        Plotly.newPlot('trajectory-plot', trajectoryData, trajectoryLayout);
        
        // Time series plot
        var timeSeriesData = [{{
            x: {timestamps},
            y: {ee_x},
            mode: 'lines',
            type: 'scatter',
            name: 'X Position',
            line: {{color: 'red'}}
        }}, {{
            x: {timestamps},
            y: {ee_y},
            mode: 'lines',
            type: 'scatter',
            name: 'Y Position',
            line: {{color: 'blue'}}
        }}];
        
        var timeSeriesLayout = {{
            title: 'Position vs Time',
            xaxis: {{title: 'Time (s)'}},
            yaxis: {{title: 'Position (m)'}},
            hovermode: 'x'
        }};
        
        Plotly.newPlot('time-series-plot', timeSeriesData, timeSeriesLayout);
    </script>
</body>
</html>
        """
        
        # Save HTML file
        with open(output_file, 'w') as f:
            f.write(html_content)
        
        print(f"✓ Interactive plot created: {output_file}")
        
        # Try to open in browser
        try:
            webbrowser.open(f"file://{Path(output_file).resolve()}")
            print("✓ Opening in web browser...")
        except Exception as e:
            print(f"⚠ Could not open browser: {e}")
        
        return output_file


def demo_visualization_methods():
    """Demonstrate all visualization methods."""
    print("\n" + "="*60)
    print("DEMO: ALTERNATIVE VISUALIZATION METHODS")
    print("="*60)
    
    # 1. Fourbar Mathematical Visualization
    print("\n1. Mathematical Fourbar Visualization")
    print("-" * 40)
    
    # Create fourbar with reasonable dimensions (in meters)
    link_lengths = [0.1, 0.15, 0.12, 0.2]  # L1, L2, L3, L4
    visualizer = FourBarVisualizer(link_lengths)
    
    # Show workspace analysis
    workspace_positions = visualizer.workspace_analysis(num_points=180)
    
    # Animate motion for a few seconds
    print("\nStarting 5-second animation...")
    visualizer.animate_motion(duration=5.0, angular_velocity=2.0)
    
    # 2. Web-based Visualization Demo
    print("\n2. Web-based Interactive Visualization")
    print("-" * 40)
    
    web_viz = WebBasedVisualizer("fourbar_demo")
    
    # Generate some sample data
    for i in range(100):
        t = i * 0.1
        theta1 = t * 0.5
        result = visualizer.calculate_positions(theta1)
        
        if result['valid']:
            ee_pos = result['end_effector']
            angles = result['angles']
            
            web_viz.add_data_point(
                timestamp=t,
                joint_angles=[angles['theta1'], angles['theta2'], angles['theta3']],
                end_effector_pos=[ee_pos[0], ee_pos[1], 0.0],
                crank_angle=np.degrees(theta1)
            )
    
    # Create interactive plot
    html_file = web_viz.create_interactive_plot()
    
    print(f"\n✓ Demo completed!")
    print(f"  Fourbar configuration: {link_lengths}")
    print(f"  Workspace points: {len(workspace_positions)}")
    print(f"  Interactive plot: {html_file}")
    
    return visualizer, web_viz


if __name__ == "__main__":
    demo_visualization_methods()
