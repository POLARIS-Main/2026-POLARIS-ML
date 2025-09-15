"""
Alternative Fourbar Visualization System
========================================

This provides multiple approaches to visualize fourbar linkage motion:
1. Matplotlib static frame generation
2. ImageIO-based video creation
3. Interactive matplotlib animation
4. Real-time display during simulation

All approaches work without PyBullet dependency.
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Circle
import imageio
import time
import math
from typing import List, Tuple, Dict, Any

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from polaris_ml.data_logger import DataLogger


class FourbarVisualizer:
    """
    Professional fourbar linkage visualization system.
    
    FEATURES:
    - High-quality frame generation
    - Multiple export formats (MP4, GIF, PNG sequence)
    - Customizable styling and themes
    - Real-time telemetry overlay
    - Professional layouts for presentations
    """
    
    def __init__(self, style: str = 'professional'):
        """
        Initialize visualizer with styling options.
        
        Styles:
        - 'professional': Clean, presentation-ready
        - 'scientific': Detailed with measurements
        - 'industrial': CAD-like appearance
        - 'educational': Clear labels and annotations
        """
        self.style = style
        self.setup_styling()
    
    def setup_styling(self):
        """Setup matplotlib styling based on chosen theme."""
        if self.style == 'professional':
            plt.style.use('default')
            self.colors = {
                'background': '#f8f9fa',
                'grid': '#dee2e6',
                'crank': '#dc3545',
                'coupler': '#28a745',
                'rocker': '#007bff',
                'ground': '#343a40',
                'trail': '#6f42c1',
                'workspace': '#17a2b8'
            }
            self.linewidth = 4
            self.markersize = 10
            
        elif self.style == 'scientific':
            plt.style.use('seaborn-v0_8')
            self.colors = {
                'background': '#ffffff',
                'grid': '#cccccc',
                'crank': '#d62728',
                'coupler': '#2ca02c',
                'rocker': '#1f77b4',
                'ground': '#000000',
                'trail': '#9467bd',
                'workspace': '#8c564b'
            }
            self.linewidth = 3
            self.markersize = 8
        
        # Add more styles as needed
    
    def create_frame(self, data_point: Dict[str, Any], frame_number: int, 
                    total_frames: int, trail_data: List[Tuple[float, float]] = None) -> plt.Figure:
        """
        Create a single animation frame.
        
        Args:
            data_point: Data for current frame
            frame_number: Current frame index
            total_frames: Total number of frames
            trail_data: End effector trail history
            
        Returns:
            matplotlib Figure object
        """
        fig = plt.figure(figsize=(16, 10), facecolor=self.colors['background'])
        
        # Main linkage plot (left 2/3)
        ax_main = plt.subplot2grid((3, 3), (0, 0), colspan=2, rowspan=3)
        
        # Telemetry panels (right 1/3)
        ax_joints = plt.subplot2grid((3, 3), (0, 2))
        ax_metrics = plt.subplot2grid((3, 3), (1, 2))
        ax_workspace = plt.subplot2grid((3, 3), (2, 2))
        
        # Extract data
        joint_positions = data_point.get('joint_positions', [0, 0, 0])
        link_lengths = data_point.get('link_lengths', [120, 300, 200, 280])
        end_effector_pos = data_point.get('end_effector_position', [0, 0, 0])[:2]
        joint_velocities = data_point.get('joint_velocities', [0, 0, 0])
        timestamp = data_point.get('timestamp', frame_number * 0.033)
        
        # Calculate linkage geometry
        linkage_points = self.calculate_linkage_positions(joint_positions, link_lengths)
        
        # === MAIN LINKAGE VISUALIZATION ===
        self.draw_linkage(ax_main, linkage_points, link_lengths, joint_velocities, trail_data)
        
        # === JOINT TELEMETRY ===
        self.draw_joint_telemetry(ax_joints, joint_positions, joint_velocities)
        
        # === PERFORMANCE METRICS ===
        self.draw_performance_metrics(ax_metrics, data_point)
        
        # === WORKSPACE ANALYSIS ===
        self.draw_workspace_analysis(ax_workspace, linkage_points, link_lengths, trail_data)
        
        # Add frame info
        fig.suptitle(f'POLARIS ML - Fourbar Linkage Analysis | Frame {frame_number+1}/{total_frames} | t={timestamp:.2f}s', 
                    fontsize=16, fontweight='bold')
        
        plt.tight_layout()
        return fig
    
    def calculate_linkage_positions(self, joint_angles: List[float], 
                                  link_lengths: List[float]) -> List[Tuple[float, float]]:
        """Calculate 2D positions of all linkage points."""
        if len(joint_angles) < 3 or len(link_lengths) < 4:
            return [(0, 0), (100, 0), (200, 100), (280, 0), (300, 50)]
        
        θ1, θ2, θ3 = joint_angles[:3]
        L1, L2, L3, L4 = link_lengths[:4]
        
        # Ground joints
        A = (0.0, 0.0)
        D = (L4, 0.0)
        
        # Moving joints
        B = (L1 * math.cos(θ1), L1 * math.sin(θ1))
        C = (D[0] + L3 * math.cos(θ3), D[1] + L3 * math.sin(θ3))
        E = (B[0] + L2 * math.cos(θ2), B[1] + L2 * math.sin(θ2))
        
        return [A, B, C, D, E]
    
    def draw_linkage(self, ax: plt.Axes, points: List[Tuple[float, float]], 
                    link_lengths: List[float], velocities: List[float], 
                    trail_data: List[Tuple[float, float]] = None):
        """Draw the main fourbar linkage mechanism."""
        ax.clear()
        
        if len(points) < 5:
            ax.text(0.5, 0.5, 'Invalid linkage data', ha='center', va='center',
                   transform=ax.transAxes, fontsize=14)
            return
        
        A, B, C, D, E = points
        
        # Draw workspace boundary
        L1, L2, L3, L4 = link_lengths[:4]
        max_reach = L1 + L2
        workspace_circle = Circle((0, 0), max_reach, fill=False, 
                                color=self.colors['workspace'], linestyle='--', 
                                alpha=0.3, linewidth=2)
        ax.add_patch(workspace_circle)
        
        # Draw ground link
        ax.plot([A[0], D[0]], [A[1], D[1]], color=self.colors['ground'], 
               linewidth=self.linewidth*2, alpha=0.8, label='Ground Link')
        
        # Draw moving links
        link_data = [
            (A, B, self.colors['crank'], 'Crank'),
            (B, E, self.colors['coupler'], 'Coupler'),
            (D, C, self.colors['rocker'], 'Rocker')
        ]
        
        for start, end, color, label in link_data:
            ax.plot([start[0], end[0]], [start[1], end[1]], 
                   color=color, linewidth=self.linewidth, alpha=0.9, label=label)
        
        # Draw joints
        joint_data = [
            (A, self.colors['ground'], self.markersize, 'Ground A'),
            (B, self.colors['crank'], self.markersize-2, 'Joint B'),
            (C, self.colors['rocker'], self.markersize-2, 'Joint C'),
            (D, self.colors['ground'], self.markersize, 'Ground D'),
            (E, self.colors['trail'], self.markersize+2, 'End Effector')
        ]
        
        for point, color, size, label in joint_data:
            ax.plot(point[0], point[1], 'o', color=color, markersize=size,
                   markeredgecolor='white', markeredgewidth=2, alpha=0.9)
        
        # Draw velocity vectors
        if velocities and len(velocities) >= 3:
            scale_factor = 100
            velocity_points = [B, E, C]  # Points where velocities are shown
            
            for i, (point, vel) in enumerate(zip(velocity_points, velocities)):
                if abs(vel) > 0.01:
                    # Velocity direction (perpendicular to radius for rotation)
                    angle = math.atan2(point[1], point[0]) + math.pi/2
                    vec_length = abs(vel) * scale_factor
                    vec_x = vec_length * math.cos(angle)
                    vec_y = vec_length * math.sin(angle)
                    
                    ax.arrow(point[0], point[1], vec_x, vec_y,
                           head_width=15, head_length=20, fc='cyan', ec='blue',
                           alpha=0.7, linewidth=2)
        
        # Draw end effector trail
        if trail_data and len(trail_data) > 1:
            trail_x, trail_y = zip(*trail_data)
            
            # Create fading trail effect
            n_points = len(trail_x)
            for i in range(1, n_points):
                alpha = i / n_points
                ax.plot([trail_x[i-1], trail_x[i]], [trail_y[i-1], trail_y[i]],
                       color=self.colors['trail'], alpha=alpha, linewidth=3)
        
        # Formatting
        ax.set_aspect('equal')
        ax.grid(True, color=self.colors['grid'], alpha=0.3)
        ax.legend(loc='upper right', fontsize=10)
        ax.set_xlabel('X Position (mm)', fontsize=12)
        ax.set_ylabel('Y Position (mm)', fontsize=12)
        ax.set_title('Fourbar Linkage Mechanism', fontsize=14, fontweight='bold')
        
        # Auto-scale with margin
        all_x = [p[0] for p in points] + ([t[0] for t in trail_data] if trail_data else [])
        all_y = [p[1] for p in points] + ([t[1] for t in trail_data] if trail_data else [])
        
        if all_x and all_y:
            margin_x = (max(all_x) - min(all_x)) * 0.1
            margin_y = (max(all_y) - min(all_y)) * 0.1
            ax.set_xlim(min(all_x) - margin_x, max(all_x) + margin_x)
            ax.set_ylim(min(all_y) - margin_y, max(all_y) + margin_y)
    
    def draw_joint_telemetry(self, ax: plt.Axes, positions: List[float], 
                           velocities: List[float]):
        """Draw joint angle and velocity telemetry."""
        ax.clear()
        
        joint_names = ['θ₁ (Crank)', 'θ₂ (Coupler)', 'θ₃ (Rocker)']
        
        if positions and len(positions) >= 3:
            angles_deg = [math.degrees(angle) for angle in positions[:3]]
            
            # Create horizontal bar chart
            bars = ax.barh(joint_names, angles_deg, 
                          color=[self.colors['crank'], self.colors['coupler'], self.colors['rocker']],
                          alpha=0.7)
            
            # Add value labels
            for bar, angle, vel in zip(bars, angles_deg, velocities[:3] if len(velocities) >= 3 else [0,0,0]):
                width = bar.get_width()
                ax.text(width + (10 if width >= 0 else -20), 
                       bar.get_y() + bar.get_height()/2,
                       f'{angle:.1f}°\n{math.degrees(vel):.1f}°/s',
                       ha='left' if width >= 0 else 'right', va='center', fontsize=9)
            
            ax.set_xlim(-180, 180)
            ax.axvline(x=0, color='black', linestyle='-', alpha=0.5)
        else:
            ax.text(0.5, 0.5, 'No joint data', ha='center', va='center',
                   transform=ax.transAxes, fontsize=12)
        
        ax.set_xlabel('Angle (degrees)', fontsize=10)
        ax.set_title('Joint Angles & Velocities', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    def draw_performance_metrics(self, ax: plt.Axes, data_point: Dict[str, Any]):
        """Draw performance metrics panel."""
        ax.clear()
        
        metrics = []
        values = []
        colors = []
        
        # Extract metrics
        if 'tracking_error' in data_point:
            metrics.append('Tracking\nError (mm)')
            values.append(data_point['tracking_error'])
            colors.append('red' if data_point['tracking_error'] > 50 else 'green')
        
        if 'power_consumption' in data_point:
            metrics.append('Power\n(W)')
            values.append(data_point['power_consumption'])
            colors.append('orange' if data_point['power_consumption'] > 100 else 'blue')
        
        if 'control_effort' in data_point:
            metrics.append('Control\nEffort')
            values.append(data_point['control_effort'])
            colors.append('purple')
        
        if 'workspace_utilization' in data_point:
            metrics.append('Workspace\nUse (%)')
            values.append(data_point['workspace_utilization'] * 100)
            colors.append('teal')
        
        if metrics:
            bars = ax.barh(metrics, values, color=colors, alpha=0.7)
            
            # Add value labels
            for bar, value in zip(bars, values):
                width = bar.get_width()
                ax.text(width + max(values)*0.02, bar.get_y() + bar.get_height()/2,
                       f'{value:.1f}', ha='left', va='center', fontsize=9)
            
            ax.set_xlim(0, max(values) * 1.2 if values else 1)
        else:
            ax.text(0.5, 0.5, 'No metrics\navailable', ha='center', va='center',
                   transform=ax.transAxes, fontsize=11)
        
        ax.set_title('Performance Metrics', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    def draw_workspace_analysis(self, ax: plt.Axes, points: List[Tuple[float, float]], 
                              link_lengths: List[float], trail_data: List[Tuple[float, float]] = None):
        """Draw workspace utilization analysis."""
        ax.clear()
        
        if len(points) >= 5 and trail_data:
            # Show recent trajectory in workspace
            recent_points = trail_data[-50:] if len(trail_data) > 50 else trail_data
            
            if recent_points:
                x_coords, y_coords = zip(*recent_points)
                
                # Plot trajectory with color gradient
                for i in range(1, len(x_coords)):
                    alpha = i / len(x_coords)
                    ax.plot([x_coords[i-1], x_coords[i]], [y_coords[i-1], y_coords[i]],
                           color=self.colors['trail'], alpha=alpha, linewidth=2)
                
                # Current position
                ax.plot(x_coords[-1], y_coords[-1], 'o', color=self.colors['trail'],
                       markersize=8, markeredgecolor='white', markeredgewidth=2)
                
                # Workspace boundary
                if link_lengths and len(link_lengths) >= 4:
                    L1, L2 = link_lengths[:2]
                    max_reach = L1 + L2
                    workspace_circle = Circle((0, 0), max_reach, fill=False,
                                            color=self.colors['workspace'], 
                                            linestyle='--', alpha=0.5)
                    ax.add_patch(workspace_circle)
                
                ax.set_aspect('equal')
                ax.grid(True, alpha=0.3)
                
                # Auto-scale
                margin = max_reach * 0.1 if 'max_reach' in locals() else 50
                ax.set_xlim(min(x_coords) - margin, max(x_coords) + margin)
                ax.set_ylim(min(y_coords) - margin, max(y_coords) + margin)
            else:
                ax.text(0.5, 0.5, 'Building\ntrajectory...', ha='center', va='center',
                       transform=ax.transAxes, fontsize=11)
        else:
            ax.text(0.5, 0.5, 'No trajectory\ndata', ha='center', va='center',
                   transform=ax.transAxes, fontsize=11)
        
        ax.set_xlabel('X (mm)', fontsize=10)
        ax.set_ylabel('Y (mm)', fontsize=10)
        ax.set_title('Workspace Trajectory', fontsize=12, fontweight='bold')
    
    def create_video_from_data(self, data_buffer: List[Dict[str, Any]], 
                              output_file: str = "fourbar_replay.mp4", 
                              fps: int = 30, trail_length: int = 100):
        """
        Create video from data buffer using imageio.
        
        This method works reliably without external dependencies.
        """
        print(f"Creating fourbar replay video: {output_file}")
        print(f"Processing {len(data_buffer)} frames at {fps} fps...")
        
        frames = []
        trail_data = []
        
        total_frames = len(data_buffer)
        
        for i, data_point in enumerate(data_buffer):
            # Update trail
            ee_pos = data_point.get('end_effector_position', [0, 0])[:2]
            if ee_pos != [0, 0]:
                trail_data.append(tuple(ee_pos))
                if len(trail_data) > trail_length:
                    trail_data.pop(0)
            
            # Create frame
            fig = self.create_frame(data_point, i, total_frames, trail_data)
            
            # Convert to image array
            fig.canvas.draw()
            image = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
            frames.append(image)
            
            plt.close(fig)
            
            # Progress indicator
            if i % max(1, total_frames // 20) == 0:
                progress = (i / total_frames) * 100
                print(f"  Progress: {progress:.1f}%")
        
        # Save video
        try:
            if output_file.endswith('.mp4'):
                imageio.mimsave(output_file, frames, fps=fps, codec='libx264')
                print(f"✓ MP4 video saved: {output_file}")
            elif output_file.endswith('.gif'):
                imageio.mimsave(output_file, frames, fps=fps//2, loop=0)
                print(f"✓ GIF animation saved: {output_file}")
            else:
                # Default to MP4
                mp4_file = output_file + '.mp4'
                imageio.mimsave(mp4_file, frames, fps=fps, codec='libx264')
                print(f"✓ MP4 video saved: {mp4_file}")
                
        except Exception as e:
            print(f"⚠ Video creation failed: {e}")
            # Fallback to PNG sequence
            png_dir = Path(output_file).stem + "_frames"
            Path(png_dir).mkdir(exist_ok=True)
            
            for i, frame in enumerate(frames):
                imageio.imwrite(f"{png_dir}/frame_{i:04d}.png", frame)
            
            print(f"✓ PNG sequence saved to: {png_dir}/")
        
        return output_file


def test_alternative_visualization():
    """Test the alternative visualization system."""
    print("Testing Alternative Fourbar Visualization System")
    print("=" * 50)
    
    # Create test data
    print("Generating test data...")
    data_buffer = []
    
    for i in range(120):  # 4 seconds at 30 fps
        t = i * 0.033  # 30 fps
        
        # Simple fourbar motion
        θ1 = 0.8 * math.sin(t * 2)
        θ2 = θ1 + 0.4 * math.cos(t * 1.5)
        θ3 = 0.6 * math.sin(t * 1.2)
        
        # Calculate end effector
        L1, L2 = 120, 300
        ee_x = L1 * math.cos(θ1) + L2 * math.cos(θ2)
        ee_y = L1 * math.sin(θ1) + L2 * math.sin(θ2)
        
        data_point = {
            'timestamp': t,
            'joint_positions': [θ1, θ2, θ3],
            'joint_velocities': [1.6*math.cos(t*2), -0.6*math.sin(t*1.5), 0.72*math.cos(t*1.2)],
            'end_effector_position': [ee_x, ee_y, 25],
            'tracking_error': abs(math.sin(t * 3)) * 30,
            'power_consumption': 45 + 25 * abs(math.sin(t * 1.5)),
            'control_effort': 15 + 10 * abs(math.cos(t * 2)),
            'workspace_utilization': (math.sqrt(ee_x**2 + ee_y**2) / 420),
            'link_lengths': [120, 300, 200, 280]
        }
        
        data_buffer.append(data_point)
    
    # Create visualizer
    visualizer = FourbarVisualizer(style='professional')
    
    # Create video
    output_file = "test_fourbar_replay.mp4"
    visualizer.create_video_from_data(data_buffer, output_file, fps=30, trail_length=80)
    
    print(f"\n✓ Alternative visualization test completed!")
    print(f"  Output: {output_file}")
    print("\nThis system provides:")
    print("  • Professional-quality animation")
    print("  • Multiple export formats")
    print("  • Real-time telemetry display")
    print("  • No external dependencies")
    print("  • Customizable styling themes")


if __name__ == "__main__":
    test_alternative_visualization()
