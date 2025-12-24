"""
RTLS 3D Visualization Module
Uses pygame to render 3D coordinate system and display tag movement trajectories in real-time
"""

import pygame
import math
import time
from typing import Dict, List, Tuple, Optional
from collections import deque
from core import RTLSCore
from trilateration import Point3D, TrilaterationResult


class Vector3D:
    """3D Vector class"""
    def __init__(self, x: float, y: float, z: float):
        self.x = x
        self.y = y
        self.z = z


class Camera3D:
    """3D Camera class - handles 3D to 2D projection"""

    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.distance = 5.0  # Camera distance
        self.angle_x = 90  # X-axis rotation angle - rotate 90 degrees around X-axis
        self.angle_y = 0  # Y-axis rotation angle
        self.scale = 200  # Scale factor
        self.offset_x = width // 2
        self.offset_y = height // 2
        self.pan_x = 0.0  # Camera pan X
        self.pan_y = 0.0  # Camera pan Y

    def project(self, point: Vector3D) -> Tuple[int, int]:
        """Project 3D point to 2D screen coordinates"""
        # Rotation transformation
        rad_x = math.radians(self.angle_x)
        rad_y = math.radians(self.angle_y)

        # Rotate around Y-axis
        x1 = point.x * math.cos(rad_y) - point.z * math.sin(rad_y)
        z1 = point.x * math.sin(rad_y) + point.z * math.cos(rad_y)
        y1 = point.y

        # Rotate around X-axis
        y2 = y1 * math.cos(rad_x) - z1 * math.sin(rad_x)
        z2 = y1 * math.sin(rad_x) + z1 * math.cos(rad_x)
        x2 = x1

        # Perspective projection
        factor = self.distance / (self.distance + z2)
        x_proj = x2 * factor * self.scale + self.offset_x + self.pan_x
        y_proj = -y2 * factor * self.scale + self.offset_y + self.pan_y  # Y-axis inverted

        return (int(x_proj), int(y_proj))

    def rotate(self, dx: int, dy: int):
        """Rotate camera"""
        self.angle_y += dx * 0.5
        self.angle_x += dy * 0.5
        # Allow 360-degree free rotation
        self.angle_y = self.angle_y % 360
        self.angle_x = self.angle_x % 360

    def zoom(self, delta: float):
        """Zoom"""
        self.scale += delta * 10
        self.scale = max(50, min(500, self.scale))

    def pan(self, dx: int, dy: int):
        """Pan camera"""
        self.pan_x += dx
        self.pan_y += dy


class RTLS3DVisualizer:
    """RTLS 3D Visualizer"""

    def __init__(self, width: int = 1200, height: int = 800):
        """Initialize visualizer"""
        pygame.init()

        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height), pygame.RESIZABLE)
        pygame.display.set_caption("RTLS 3D Real-time Positioning Visualization")

        self.clock = pygame.time.Clock()
        self.running = True

        # Camera
        self.camera = Camera3D(width, height)

        # Color definitions
        self.COLOR_BG = (20, 20, 30)
        self.COLOR_GRID = (50, 50, 60)
        self.COLOR_AXIS_X = (255, 100, 100)
        self.COLOR_AXIS_Y = (100, 255, 100)
        self.COLOR_AXIS_Z = (100, 100, 255)
        self.COLOR_ANCHOR = (255, 200, 0)
        self.COLOR_TAG = (0, 255, 255)
        self.COLOR_TRAIL = (100, 200, 255)
        self.COLOR_TEXT = (255, 255, 255)

        # Fonts
        self.font_large = pygame.font.Font(None, 36)
        self.font_medium = pygame.font.Font(None, 24)
        self.font_small = pygame.font.Font(None, 18)

        # Anchor data
        self.anchors: Dict[int, Vector3D] = {}

        # Tag data
        self.tags: Dict[int, Vector3D] = {}
        self.tag_trails: Dict[int, deque] = {}  # Trails
        self.trail_length = 50  # Trail length

        # Mouse control
        self.mouse_left_down = False
        self.mouse_right_down = False
        self.last_mouse_pos = (0, 0)

        # Statistics
        self.fps = 0
        self.update_count = 0
        self.last_update_time = time.time()

    def add_anchor(self, anchor_id: int, x: float, y: float, z: float):
        """Add anchor"""
        self.anchors[anchor_id] = Vector3D(x, y, z)

    def update_tag_position(self, tag_id: int, x: float, y: float, z: float):
        """Update tag position"""
        position = Vector3D(x, y, z)
        self.tags[tag_id] = position

        # Update trail
        if tag_id not in self.tag_trails:
            self.tag_trails[tag_id] = deque(maxlen=self.trail_length)
        self.tag_trails[tag_id].append(position)

        self.update_count += 1

    def draw_grid(self):
        """Draw grid"""
        grid_size = 2.0
        grid_step = 0.5

        # Draw ground grid
        for i in range(int(-grid_size / grid_step), int(grid_size / grid_step) + 1):
            x = i * grid_step
            # X direction lines
            p1 = self.camera.project(Vector3D(x, 0, -grid_size))
            p2 = self.camera.project(Vector3D(x, 0, grid_size))
            pygame.draw.line(self.screen, self.COLOR_GRID, p1, p2, 1)

            # Z direction lines
            z = i * grid_step
            p1 = self.camera.project(Vector3D(-grid_size, 0, z))
            p2 = self.camera.project(Vector3D(grid_size, 0, z))
            pygame.draw.line(self.screen, self.COLOR_GRID, p1, p2, 1)

    def draw_axes(self):
        """Draw coordinate axes"""
        origin = self.camera.project(Vector3D(0, 0, 0))
        axis_length = 1.0

        # X-axis (red)
        x_end = self.camera.project(Vector3D(axis_length, 0, 0))
        pygame.draw.line(self.screen, self.COLOR_AXIS_X, origin, x_end, 3)
        text = self.font_small.render("X", True, self.COLOR_AXIS_X)
        self.screen.blit(text, (x_end[0] + 5, x_end[1]))

        # Y-axis (green)
        y_end = self.camera.project(Vector3D(0, axis_length, 0))
        pygame.draw.line(self.screen, self.COLOR_AXIS_Y, origin, y_end, 3)
        text = self.font_small.render("Y", True, self.COLOR_AXIS_Y)
        self.screen.blit(text, (y_end[0] + 5, y_end[1]))

        # Z-axis (blue)
        z_end = self.camera.project(Vector3D(0, 0, axis_length))
        pygame.draw.line(self.screen, self.COLOR_AXIS_Z, origin, z_end, 3)
        text = self.font_small.render("Z", True, self.COLOR_AXIS_Z)
        self.screen.blit(text, (z_end[0] + 5, z_end[1]))

    def draw_anchors(self):
        """Draw anchors"""
        for anchor_id, pos in self.anchors.items():
            # Project to screen
            screen_pos = self.camera.project(pos)

            # Draw anchor (cube)
            size = 8
            pygame.draw.rect(self.screen, self.COLOR_ANCHOR,
                           (screen_pos[0] - size//2, screen_pos[1] - size//2, size, size))

            # Draw anchor ID
            text = self.font_small.render(f"A{anchor_id}", True, self.COLOR_ANCHOR)
            self.screen.blit(text, (screen_pos[0] + 10, screen_pos[1] - 10))

            # Draw coordinates
            coord_text = f"({pos.x:.2f}, {pos.y:.2f}, {pos.z:.2f})"
            text = self.font_small.render(coord_text, True, self.COLOR_ANCHOR)
            self.screen.blit(text, (screen_pos[0] + 10, screen_pos[1] + 5))

    def draw_tags(self):
        """Draw tags and trails"""
        for tag_id, pos in self.tags.items():
            # Draw trail
            if tag_id in self.tag_trails and len(self.tag_trails[tag_id]) > 1:
                trail = self.tag_trails[tag_id]
                points = [self.camera.project(p) for p in trail]

                # Draw trail lines with color gradient
                for i in range(len(points) - 1):
                    alpha = int(255 * (i + 1) / len(points))
                    color = (
                        self.COLOR_TRAIL[0] * alpha // 255,
                        self.COLOR_TRAIL[1] * alpha // 255,
                        self.COLOR_TRAIL[2] * alpha // 255
                    )
                    pygame.draw.line(self.screen, color, points[i], points[i + 1], 2)

            # Project current position to screen
            screen_pos = self.camera.project(pos)

            # Draw tag (circle)
            pygame.draw.circle(self.screen, self.COLOR_TAG, screen_pos, 10)
            pygame.draw.circle(self.screen, (255, 255, 255), screen_pos, 10, 2)

            # Draw tag ID
            text = self.font_medium.render(f"T{tag_id}", True, self.COLOR_TAG)
            self.screen.blit(text, (screen_pos[0] + 15, screen_pos[1] - 15))

            # Draw coordinates
            coord_text = f"({pos.x:.3f}, {pos.y:.3f}, {pos.z:.3f})"
            text = self.font_small.render(coord_text, True, self.COLOR_TAG)
            self.screen.blit(text, (screen_pos[0] + 15, screen_pos[1] + 5))

    def draw_info(self):
        """Draw info panel"""
        y_offset = 10
        line_height = 25

        # Title
        title = self.font_large.render("RTLS 3D Real-time Positioning", True, self.COLOR_TEXT)
        self.screen.blit(title, (10, y_offset))
        y_offset += 40

        # FPS
        fps_text = self.font_small.render(f"FPS: {int(self.fps)}", True, self.COLOR_TEXT)
        self.screen.blit(fps_text, (10, y_offset))
        y_offset += line_height

        # Camera info
        cam_text = self.font_small.render(
            f"View: X={self.camera.angle_x:.1f}° Y={self.camera.angle_y:.1f}°",
            True, self.COLOR_TEXT
        )
        self.screen.blit(cam_text, (10, y_offset))
        y_offset += line_height

        zoom_text = self.font_small.render(
            f"Zoom: {self.camera.scale:.0f}",
            True, self.COLOR_TEXT
        )
        self.screen.blit(zoom_text, (10, y_offset))
        y_offset += line_height

        # Anchor count
        anchor_text = self.font_small.render(
            f"Anchors: {len(self.anchors)}",
            True, self.COLOR_ANCHOR
        )
        self.screen.blit(anchor_text, (10, y_offset))
        y_offset += line_height

        # Tag count
        tag_text = self.font_small.render(
            f"Tags: {len(self.tags)}",
            True, self.COLOR_TAG
        )
        self.screen.blit(tag_text, (10, y_offset))
        y_offset += line_height

        # Update count
        update_text = self.font_small.render(
            f"Updates: {self.update_count}",
            True, self.COLOR_TEXT
        )
        self.screen.blit(update_text, (10, y_offset))
        y_offset += line_height + 10

        # Controls help
        help_texts = [
            "Controls:",
            "Left drag - Rotate view",
            "Right drag - Pan camera",
            "Scroll - Zoom",
            "R - Reset view",
            "C - Clear trails",
            "ESC - Exit"
        ]
        for text in help_texts:
            help_surface = self.font_small.render(text, True, (150, 150, 150))
            self.screen.blit(help_surface, (10, y_offset))
            y_offset += 20

    def handle_events(self):
        """Handle events"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False

            elif event.type == pygame.VIDEORESIZE:
                # Handle window resize
                self.width = event.w
                self.height = event.h
                self.screen = pygame.display.set_mode((self.width, self.height), pygame.RESIZABLE)
                # Update camera projection parameters
                self.camera.width = self.width
                self.camera.height = self.height
                self.camera.offset_x = self.width // 2
                self.camera.offset_y = self.height // 2

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                elif event.key == pygame.K_r:
                    # Reset view
                    self.camera.angle_x = 90
                    self.camera.angle_y = 0
                    self.camera.scale = 200
                    self.camera.pan_x = 0.0
                    self.camera.pan_y = 0.0
                elif event.key == pygame.K_c:
                    # Clear trails
                    self.tag_trails.clear()

            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:  # Left button
                    self.mouse_left_down = True
                    self.last_mouse_pos = event.pos
                elif event.button == 3:  # Right button
                    self.mouse_right_down = True
                    self.last_mouse_pos = event.pos

            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    self.mouse_left_down = False
                elif event.button == 3:
                    self.mouse_right_down = False

            elif event.type == pygame.MOUSEMOTION:
                if self.mouse_left_down:
                    # Left drag - rotate view
                    dx = event.pos[0] - self.last_mouse_pos[0]
                    dy = event.pos[1] - self.last_mouse_pos[1]
                    self.camera.rotate(dx, dy)
                    self.last_mouse_pos = event.pos
                elif self.mouse_right_down:
                    # Right drag - pan camera
                    dx = event.pos[0] - self.last_mouse_pos[0]
                    dy = event.pos[1] - self.last_mouse_pos[1]
                    self.camera.pan(dx, dy)
                    self.last_mouse_pos = event.pos

            elif event.type == pygame.MOUSEWHEEL:
                self.camera.zoom(event.y)

    def render(self):
        """Render one frame"""
        # Clear screen
        self.screen.fill(self.COLOR_BG)

        # Draw 3D scene
        self.draw_grid()
        self.draw_axes()
        self.draw_anchors()
        self.draw_tags()

        # Draw UI
        self.draw_info()

        # Update display
        pygame.display.flip()

    def update(self):
        """Update logic"""
        # Calculate FPS
        self.fps = self.clock.get_fps()

    def run(self):
        """Run visualizer (standalone mode)"""
        while self.running:
            self.handle_events()
            self.update()
            self.render()
            self.clock.tick(60)  # 60 FPS

        pygame.quit()

    def process_frame(self):
        """Process one frame (for RTLS integration)"""
        self.handle_events()
        self.update()
        self.render()
        self.clock.tick(60)
        return self.running


# ==================== Main Functions ====================

def main():
    """Main function - Demo mode"""
    print("=== RTLS 3D Visualization Demo ===\n")

    # Create visualizer
    visualizer = RTLS3DVisualizer()

    # Add sample anchors (rectangular layout)
    visualizer.add_anchor(0, 0.0, 0.0, 0.0)
    visualizer.add_anchor(1, 1.5, 0.0, 0.0)
    visualizer.add_anchor(2, 1.5, 1.5, 0.0)
    visualizer.add_anchor(3, 0.0, 1.5, 0.0)

    # Add sample tag
    visualizer.update_tag_position(0, 0.75, 0.75, 0.5)

    print("Visualizer started")
    print("Use mouse to drag and rotate view, scroll to zoom")
    print("Press ESC to exit\n")

    # Run visualizer
    visualizer.run()


def main_with_rtls():
    """Main function - RTLS system integration"""
    print("=== RTLS 3D Real-time Positioning Visualization ===\n")

    # Create visualizer
    visualizer = RTLS3DVisualizer()

    # Create RTLS core instance
    rtls = RTLSCore(
        enable_positioning=True,
        enable_kalman=True,
        enable_ma_filter=True
    )

    # Configure anchors
    print("Configuring anchors...")
    anchors_config = [
        (0, 0.0, 0.0, 0.0),
        (1, 1.5, 0.0, 0.0),
        (2, 1.5, 1.5, 0.0),
        (3, 0.0, 1.5, 0.0)
    ]

    for anchor_id, x, y, z in anchors_config:
        rtls.add_anchor(anchor_id, x, y, z)
        visualizer.add_anchor(anchor_id, x, y, z)

    print("Anchor configuration complete\n")

    # Define callback functions
    def on_connected(version: str, config: str):
        print(f"✓ Device connected successfully!")
        print(f"  Version: {version}")
        print(f"  Config: {config}")
        print("\nStarting to receive data and display in real-time...\n")

    def on_position(tag_id: int, position: Point3D, result_code: int):
        # Update tag position in visualizer
        visualizer.update_tag_position(tag_id, position.x, position.y, position.z)

    def on_error(error: str):
        print(f"Error: {error}")

    # Set callbacks
    rtls.on_connected = on_connected
    rtls.on_position_calculated = on_position
    rtls.on_error = on_error

    # Auto-connect device
    if rtls.auto_connect():
        print("Waiting for data... (Press ESC or close window to exit)\n")

        # Main loop
        try:
            while visualizer.running:
                # Process one frame of visualizer
                if not visualizer.process_frame():
                    break

                # Short sleep to avoid high CPU usage
                time.sleep(0.001)

        except KeyboardInterrupt:
            print("\n\nClosing...")

        finally:
            rtls.disconnect()
            pygame.quit()
            print("Exited")

    else:
        print("Connection failed, please check device connection")
        pygame.quit()


if __name__ == "__main__":
    # Run demo mode (no hardware required)
    # main()

    # Run real-time positioning mode (requires RTLS hardware connection)
    main_with_rtls()
