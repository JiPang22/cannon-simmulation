import pygame
import numpy as np
import time
import math
import random
from typing import List, Tuple, Callable

# ---------------------------
# Physics Constants (SI Units)
# ---------------------------
G = 6.67430e-11
M_earth = 5.97219e24  # Mass of Earth
R_earth = 6.371e6 / 2.0  # Half the original Radius of Earth (User request)
mu_earth = G * M_earth  # Gravitational parameter

# Simulation Scale: screen pixel = scale meters
INITIAL_SCALE = (R_earth * 1.5 * 2) / 1000  # Adjusted scale based on new R_earth
MIN_SCALE = 200.0
MAX_SCALE = 5e6

# Time Step
DT = 1.0


# ---------------------------
# Utility: RK4 Integration (Gravity Acceleration)
# ---------------------------
def gravity_acceleration(pos: np.ndarray, bodies: List[dict]) -> np.ndarray:
    """Calculates gravitational acceleration vector."""
    a = np.zeros(2)
    for b in bodies:
        r_vec = b['pos'] - pos
        r = np.linalg.norm(r_vec)
        if r == 0:
            continue
        # Acceleration formula: mu * r_vec / r^3
        a += b['mu'] * r_vec / (r ** 3)
    return a


def rk4_step(pos: np.ndarray, vel: np.ndarray, dt: float, bodies: List[dict]) -> Tuple[np.ndarray, np.ndarray]:
    """Performs one step of Runge-Kutta 4th order integration."""

    def deriv(p, v):
        # returns (velocity vector, acceleration vector)
        return v, gravity_acceleration(p, bodies)

    # K1
    k1_v, k1_a = deriv(pos, vel)

    # K2
    k2_v, k2_a = deriv(pos + 0.5 * dt * k1_v, vel + 0.5 * dt * k1_a)

    # K3
    k3_v, k3_a = deriv(pos + 0.5 * dt * k2_v, vel + 0.5 * dt * k2_a)

    # K4
    k4_v, k4_a = deriv(pos + dt * k3_v, vel + dt * k3_a)

    # Final step
    pos_next = pos + dt * (k1_v + 2 * k2_v + 2 * k3_v + k4_v) / 6.0
    vel_next = vel + dt * (k1_a + 2 * k2_a + 2 * k3_a + k4_a) / 6.0
    return pos_next, vel_next


# ---------------------------
# Pygame UI Elements
# ---------------------------

class Button:
    """A clickable button element for Pygame."""

    def __init__(self, x, y, width, height, text, font, color, hover_color, action: Callable):
        self.rect = pygame.Rect(x, y, width, height)
        self.text = text
        self.font = font
        self.color = color
        self.hover_color = hover_color
        self.action = action
        self.is_hovered = False

    def draw(self, screen: pygame.Surface):
        """Draws the button on the screen."""
        current_color = self.hover_color if self.is_hovered else self.color
        pygame.draw.rect(screen, current_color, self.rect, border_radius=5)
        pygame.draw.rect(screen, (200, 200, 200), self.rect, 2, border_radius=5)  # Border

        text_surf = self.font.render(self.text, True, (255, 255, 255))
        text_rect = text_surf.get_rect(center=self.rect.center)
        screen.blit(text_surf, text_rect)

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Handles mouse events for the button."""
        if event.type == pygame.MOUSEMOTION:
            self.is_hovered = self.rect.collidepoint(event.pos)
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.is_hovered:
                self.action()
                return True
        return False


class Slider:
    """A draggable slider element for Pygame."""

    def __init__(self, x, y, width, height, min_val, max_val, initial_val, text, font, slider_color=(150, 150, 150),
                 knob_color=(200, 200, 200)):
        self.rect = pygame.Rect(x, y, width, height)
        self.min_val = min_val
        self.max_val = max_val
        self.current_val = initial_val
        self.text = text
        self.font = font
        self.slider_color = slider_color
        self.knob_color = knob_color
        self.dragging = False

        self._update_knob_pos_from_value()

    def _update_knob_pos_from_value(self):
        """Calculates knob position based on current value."""
        # Ensure max_val > min_val to avoid division by zero
        if self.max_val == self.min_val:
            normalized_val = 0.5
        else:
            normalized_val = (self.current_val - self.min_val) / (self.max_val - self.min_val)

        self.knob_x = int(self.rect.x + normalized_val * self.rect.width)
        self.knob_radius = self.rect.height // 2

    def _update_value_from_knob_pos(self):
        """Calculates value based on current knob position."""
        normalized_pos = (self.knob_x - self.rect.x) / self.rect.width
        self.current_val = self.min_val + normalized_pos * (self.max_val - self.min_val)
        # Clamp value to bounds
        self.current_val = max(self.min_val, min(self.max_val, self.current_val))

    def draw(self, screen: pygame.Surface):
        """Draws the slider and current value."""
        # Draw text label and value
        text_surf = self.font.render(f"{self.text}: {self.current_val:.1f}", True, (255, 255, 255))
        screen.blit(text_surf, (self.rect.x, self.rect.y - 20))

        # Draw slider rail
        pygame.draw.line(screen, self.slider_color, (self.rect.x, self.rect.centery),
                         (self.rect.right, self.rect.centery), 4)

        # Draw knob
        pygame.draw.circle(screen, self.knob_color, (self.knob_x, self.rect.centery), self.knob_radius)
        pygame.draw.circle(screen, (100, 100, 100), (self.knob_x, self.rect.centery), self.knob_radius, 2)

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Handles mouse events for the slider."""
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            knob_rect = pygame.Rect(self.knob_x - self.knob_radius, self.rect.centery - self.knob_radius,
                                    self.knob_radius * 2, self.knob_radius * 2)

            # Check if mouse clicked on the rail or the knob
            if self.rect.collidepoint(event.pos) or knob_rect.collidepoint(event.pos):
                self.dragging = True
                self.knob_x = event.pos[0]
                self.knob_x = max(self.rect.x, min(self.rect.right, self.knob_x))  # Clamp to rail
                self._update_value_from_knob_pos()
                return True
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.dragging = False
            return False
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            self.knob_x = event.pos[0]
            # Clamp knob position
            self.knob_x = max(self.rect.x, min(self.rect.right, self.knob_x))
            self._update_value_from_knob_pos()
            return True
        return False

    def get_value(self):
        return self.current_val

    def set_value(self, val):
        """Sets the slider value externally and updates knob position."""
        self.current_val = max(self.min_val, min(self.max_val, val))
        self._update_knob_pos_from_value()


# ---------------------------
# Simulator Class
# ---------------------------
class CannonSimulator:
    def __init__(self):
        self.cannon_surface_angle = 0.0
        # 발사각은 라디안으로 저장되며, 초기값은 45도(파이/4)로 설정
        self.barrel_angle = math.radians(45.0)
        self.init_speed = 7800.0

        self.projectile_pos: np.ndarray | None = None
        self.projectile_vel: np.ndarray | None = None
        # projectile_active가 False일 때만 화살표(포신)가 표시됩니다.
        self.projectile_active = False

        self.sim_time = 0.0
        self.max_sim_time = 3600.0 * 2  # Max 2 hours of simulation

        self.scale = INITIAL_SCALE
        self.cam_pos = np.array([0.0, 0.0], dtype=float)
        self.follow_projectile = True
        self.time_multiplier = 1.0
        self.stage = 1
        self.success = False
        self.traj: List[np.ndarray] = []

        # Generate Pangaea polygon points only once
        self.pangaea_polygon_points: List[np.ndarray] = self.generate_pangaea_polygon()

    def generate_pangaea_polygon(self) -> List[np.ndarray]:
        """
        Generates a simplified, closed polygon shape resembling a single continent (Pangaea).
        The coordinates are normalized to R_earth.
        """
        points = []
        num_segments = 80  # Number of points to define the coastline

        # Define the rough shape parameters
        center_x = R_earth * 0.05
        center_y = R_earth * 0.2
        avg_radius = R_earth * 0.9
        noise_amplitude = R_earth * 0.15

        for i in range(num_segments):
            angle = 2 * math.pi * (i / num_segments)
            # Basic circular path
            base_x = center_x + avg_radius * math.cos(angle)
            base_y = center_y + avg_radius * math.sin(angle)

            # Add Perlin/Simplex noise or simple random offset for coastline detail
            # Using simple sinusoidal noise for a slightly more complex shape
            noise_x = noise_amplitude * math.sin(angle * 7) * random.uniform(0.5, 1.0)
            noise_y = noise_amplitude * math.cos(angle * 5) * random.uniform(0.5, 1.0)

            x = base_x + noise_x
            y = base_y + noise_y

            # Clamp the points to ensure they roughly stay within the Earth's radius
            r = np.linalg.norm(np.array([x, y]))
            if r > R_earth * 0.95:
                x *= (R_earth * 0.95 / r)
                y *= (R_earth * 0.95 / r)

            points.append(np.array([x, y]))

        return points

    def get_cannon_world(self):
        """Calculates cannon position, tangent, and normal vectors."""
        theta = self.cannon_surface_angle
        # Position vector (on surface)
        pos = np.array([R_earth * math.cos(theta), R_earth * math.sin(theta)])
        # Tangent vector (horizontal to surface, perpendicular to normal)
        tangent = np.array([-math.sin(theta), math.cos(theta)])
        # Normal vector (vertical/radial to surface, pointing away from center)
        normal = pos / np.linalg.norm(pos)
        return pos, tangent, normal

    def fire(self):
        """Initiates the projectile launch."""
        pos, tangent, normal = self.get_cannon_world()

        # 발사각(self.barrel_angle)은 tangent를 기준으로 합니다.
        # dir_vec: (cos(angle) * tangent) + (sin(angle) * normal)
        dir_vec = math.cos(self.barrel_angle) * tangent + math.sin(self.barrel_angle) * normal
        v0 = self.init_speed * dir_vec

        # Set initial projectile state slightly above the surface
        self.projectile_pos = pos + dir_vec * 10.0
        self.projectile_vel = v0
        self.projectile_active = True
        self.sim_time = 0.0
        self.traj = [self.projectile_pos.copy()]
        self.success = False

    def reset(self):
        """Resets the simulation state."""
        self.projectile_active = False  # Resetting sets this to False, making the arrow visible again.
        self.projectile_pos = None
        self.projectile_vel = None
        self.sim_time = 0.0
        self.traj = []
        self.success = False

    def update(self, dt: float):
        """Updates the physical state of the projectile."""
        # Central body: Earth at origin
        bodies = [{'pos': np.array([0.0, 0.0]), 'mu': mu_earth}]

        if self.projectile_active:
            # Use sub-stepping for stability (4 steps per physics DT)
            steps = max(1, int(dt / 0.5))
            subdt = dt / steps

            for _ in range(steps):
                # Ensure self.projectile_pos is not None before calling rk4_step
                if self.projectile_pos is None or self.projectile_vel is None:
                    self.projectile_active = False
                    return

                self.projectile_pos, self.projectile_vel = rk4_step(self.projectile_pos, self.projectile_vel, subdt,
                                                                    bodies)
                self.traj.append(self.projectile_pos.copy())
                self.sim_time += subdt

                # Check for impact with Earth's surface
                r = np.linalg.norm(self.projectile_pos)
                if r <= R_earth:
                    self.projectile_active = False
                    return

                # Orbital success check (Stage 1: Stable orbit required)
                if self.stage == 1:
                    rel_r = np.linalg.norm(self.projectile_pos)
                    v2 = np.dot(self.projectile_vel, self.projectile_vel)
                    energy = 0.5 * v2 - mu_earth / rel_r  # Specific orbital energy

                    if energy < 0:  # Check for elliptical (bound) orbit
                        # Check if it survived initial stages and apoapsis is far enough
                        min_r = min(np.linalg.norm(p) for p in self.traj[-500:]) if len(
                            self.traj) >= 10 else np.linalg.norm(self.projectile_pos)
                        if min_r - R_earth > 100e3 and self.sim_time > 60.0:
                            if not self.success:
                                self.success = True

            # Timeout check
            if self.sim_time > self.max_sim_time:
                self.projectile_active = False

    def world_to_screen(self, world_pos: np.ndarray, screen_size: Tuple[int, int]) -> np.ndarray:
        """Converts world coordinates (meters) to screen coordinates (pixels)."""
        sx, sy = screen_size
        rel = (world_pos - self.cam_pos) / self.scale
        # Invert Y axis for screen rendering (Pygame y increases downwards)
        return np.array([sx / 2 + rel[0], sy / 2 - rel[1]])


# ---------------------------
# Pygame Render Loop
# ---------------------------
def run_pygame(sim: CannonSimulator):
    pygame.init()
    size = (1000, 700)
    screen = pygame.display.set_mode(size)
    pygame.display.set_caption("Orbital Cannon Simulation (Pangaea)")
    clock = pygame.time.Clock()

    # Fonts
    font_small = pygame.font.SysFont('Inter', 18)
    font_medium = pygame.font.SysFont('Inter', 20)
    font_large = pygame.font.SysFont('Inter', 24)

    # UI Element Initialization
    ui_elements: List[Button | Slider] = []

    # --- SLIDERS ---
    # Initial Speed Slider
    # 최대 발사 속도를 15000 m/s 에서 30000 m/s로 두 배 증가시켰습니다.
    speed_slider = Slider(10, 600, 200, 20, 0, 30000, sim.init_speed, "Initial Velocity (m/s)", font_medium)
    ui_elements.append(speed_slider)

    # Barrel Angle Slider (제한: 0도에서 90도)
    barrel_angle_slider = Slider(10, 650, 200, 20, 0.0, 90.0, 45.0, "Barrel Angle (deg) [0° to 90°]", font_medium)
    ui_elements.append(barrel_angle_slider)

    # Time Multiplier Slider
    time_mult_slider = Slider(250, 600, 200, 20, 0.1, 50.0, sim.time_multiplier, "Time Multiplier (x)", font_medium)
    ui_elements.append(time_mult_slider)

    # --- BUTTONS ---
    fire_button = Button(500, 600, 100, 40, "FIRE", font_large, (50, 150, 50), (70, 170, 70), sim.fire)
    ui_elements.append(fire_button)

    reset_button = Button(500, 650, 100, 40, "RESET", font_large, (150, 50, 50), (170, 70, 70), sim.reset)
    ui_elements.append(reset_button)

    def toggle_camera_mode_action():
        sim.follow_projectile = not sim.follow_projectile
        cam_toggle_button.text = f"Cam: {'Projectile Tracking' if sim.follow_projectile else 'Manual Pan'}"

    cam_toggle_button = Button(620, 600, 200, 40,
                               f"Cam: {'Projectile Tracking' if sim.follow_projectile else 'Manual Pan'}", font_medium,
                               (50, 50, 150), (70, 70, 170), toggle_camera_mode_action)
    ui_elements.append(cam_toggle_button)

    running = True
    last_time = time.time()
    mouse_down_for_cam_pan = False
    last_mouse_pos = None

    while running:
        # Check if a UI element handles the event
        ui_event_handled = False

        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.MOUSEWHEEL:
                if ev.y > 0:
                    sim.scale = max(MIN_SCALE, sim.scale * 0.8)
                else:
                    sim.scale = min(MAX_SCALE, sim.scale * 1.25)
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_r:
                    sim.reset()

            # --- UI Event Handling ---
            for element in ui_elements:
                if element.handle_event(ev):
                    ui_event_handled = True
                    # Update Simulator State from Slider
                    if isinstance(element, Slider):
                        if element is speed_slider:
                            sim.init_speed = element.get_value()
                        elif element is barrel_angle_slider:
                            # 발사각 제한 적용: 0도에서 90도 사이의 값만 허용
                            angle_deg = element.get_value()
                            # Clamping to [0.0, 90.0]
                            clamped_angle_deg = max(0.0, min(90.0, angle_deg))

                            # 슬라이더 값이 변경되었을 경우, 슬라이더 UI도 업데이트
                            if angle_deg != clamped_angle_deg:
                                element.set_value(clamped_angle_deg)

                            sim.barrel_angle = math.radians(clamped_angle_deg)
                        elif element is time_mult_slider:
                            sim.time_multiplier = element.get_value()
                    break

                    # --- Camera Panning (Only if not following projectile AND no UI element was clicked) ---
            if not ui_event_handled and not sim.follow_projectile:
                if ev.type == pygame.MOUSEBUTTONDOWN:
                    if ev.button == 1:
                        mouse_down_for_cam_pan = True
                        last_mouse_pos = pygame.mouse.get_pos()
                elif ev.type == pygame.MOUSEBUTTONUP:
                    if ev.button == 1:
                        mouse_down_for_cam_pan = False
                elif ev.type == pygame.MOUSEMOTION and mouse_down_for_cam_pan:
                    current_mouse_pos = pygame.mouse.get_pos()
                    delta_x = current_mouse_pos[0] - last_mouse_pos[0]
                    delta_y = current_mouse_pos[1] - last_mouse_pos[1]
                    # Convert pixel movement to world distance based on current scale
                    sim.cam_pos[0] -= delta_x * sim.scale
                    sim.cam_pos[1] += delta_y * sim.scale
                    last_mouse_pos = current_mouse_pos

        # --- Physics Update ---
        now = time.time()
        frame_dt = now - last_time
        last_time = now
        frame_dt = min(frame_dt, 0.2)  # Cap frame time for stability

        # Determine number of sub-steps based on time multiplier
        nsteps = max(1, int(frame_dt / (DT / 4)))
        subdt = frame_dt / nsteps

        for _ in range(nsteps):
            sim.update(subdt * sim.time_multiplier)

        # --- Camera Control ---
        if sim.follow_projectile and sim.projectile_active and sim.projectile_pos is not None:
            sim.cam_pos = sim.projectile_pos

        # --- RENDER ---
        screen.fill((10, 10, 40))  # Dark blue/space background

        # 1. Draw Earth (Ocean)
        earth_screen = sim.world_to_screen(np.array([0.0, 0.0]), size)
        earth_px = max(2, int(R_earth / sim.scale))
        pygame.draw.circle(screen, (20, 100, 200), earth_screen.astype(int), earth_px)  # Blue ocean

        # 2. Draw Pangaea Continent (Filled Polygon)
        if sim.scale < 1e6 and len(sim.pangaea_polygon_points) > 2:  # Don't draw if too zoomed out
            # Convert world points to screen points
            screen_points = [sim.world_to_screen(p_world, size) for p_world in sim.pangaea_polygon_points]

            # Draw the filled polygon for the continent
            try:
                pygame.draw.polygon(screen, (40, 140, 60), [tuple(p.astype(int)) for p in screen_points])
            except ValueError:
                pass

                # 3. Draw Cannon on Surface
        cpos, tangent, normal = sim.get_cannon_world()
        c_screen = sim.world_to_screen(cpos, size)

        # Cannon Marker (대포 위치 마커) - 발사 여부와 상관없이 표시
        pygame.draw.circle(screen, (255, 160, 0), c_screen.astype(int), max(3, int(5 * 1000 / sim.scale)))

        # Cannon Barrel (발사 방향 화살표) - 발사체가 활성화되지 않은 상태(준비 또는 리셋 상태)에서만 표시
        if not sim.projectile_active:
            barrel_dir = math.cos(sim.barrel_angle) * tangent + math.sin(sim.barrel_angle) * normal

            # Define the end point of the barrel (where the projectile is launched from)
            barrel_length_world = R_earth * 0.12  # Increase length for better visual
            barrel_end = cpos + barrel_dir * barrel_length_world
            barrel_end_s = sim.world_to_screen(barrel_end, size)

            # Screen coordinates for calculation
            start_s = c_screen.astype(float)
            tip_s = barrel_end_s.astype(float)

            # --- Arrow Drawing Logic ---

            line_color = (220, 220, 220)
            line_width = 6  # Thicker line

            # Vector from start to tip
            direction_vec = tip_s - start_s
            length = np.linalg.norm(direction_vec)

            if length > 0:
                # 1. Draw the main barrel body (thick line)
                pygame.draw.line(screen, line_color, start_s.astype(int), tip_s.astype(int), line_width)

                # 2. Draw Arrowhead
                arrow_length_px = 15
                arrow_width_px = 5

                unit_vec = direction_vec / length
                # Perpendicular vector (rotated 90 degrees counter-clockwise)
                perp_vec = np.array([-unit_vec[1], unit_vec[0]])

                # Base of the arrowhead (slightly before the tip)
                base_s = tip_s - unit_vec * arrow_length_px

                # Arrowhead polygon points (Tip, Left side, Right side)
                arrowhead_points = [
                    tip_s,
                    base_s + perp_vec * arrow_width_px,
                    base_s - perp_vec * arrow_width_px
                ]

                # Draw the arrowhead polygon
                pygame.draw.polygon(screen, line_color, [p.astype(int) for p in arrowhead_points])

        # 4. Trajectory (Yellow Line)
        if len(sim.traj) >= 2:
            # Only draw the last 2000 points for performance
            pts = [sim.world_to_screen(p, size) for p in sim.traj[-2000:]]
            int_pts = [tuple(p.astype(int)) for p in pts]
            if len(int_pts) >= 2:
                pygame.draw.lines(screen, (255, 255, 0), False, int_pts, 1)

        # 5. Projectile (Red Dot)
        if sim.projectile_pos is not None:
            proj_s = sim.world_to_screen(sim.projectile_pos, size)
            pygame.draw.circle(screen, (255, 50, 50), proj_s.astype(int), max(2, int(4 * 1000 / sim.scale)))

        # 6. HUD (Heads-Up Display)
        info_lines = [
            f"Stage: {sim.stage} (Target: Stable Orbit)",
            f"Time: {sim.sim_time:.1f} s",
            f"Scale: 1px = {sim.scale:.0f} m",
            f"Projectile Active: {sim.projectile_active}",
            f"Orbit Status: {'SUCCESS' if sim.success else 'In Progress'}"
        ]
        y_offset = 8
        for line in info_lines:
            surf = font_small.render(line, True, (240, 240, 240))
            screen.blit(surf, (8, y_offset))
            y_offset += 18

        # 7. Draw UI Elements (Sliders and Buttons)
        for element in ui_elements:
            element.draw(screen)

        pygame.display.flip()
        clock.tick(60)  # Limit to 60 FPS

    pygame.quit()


# ---------------------------
# Main Execution
# ---------------------------
def main():
    sim = CannonSimulator()
    run_pygame(sim)


if __name__ == "__main__":
    main()
