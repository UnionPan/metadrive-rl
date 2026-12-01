"""Headless OpenGL camera for the original Ridge Road demo scene."""

from __future__ import annotations

import moderngl
import numpy as np

from .ridge_road import END_X, ROAD_LIMIT, START_X, road_points

CAMERA_GLSL = """
uniform vec2 resolution;
uniform vec2 focal;
uniform vec2 principal;
uniform mat3 camera_rotation;
uniform vec3 camera_xyz;
const float near_z = 0.08;
const float far_z = 1800.0;

float depth_from_z(float z) {
    return (far_z - near_z * far_z / z) / (far_z - near_z);
}
"""

SKY_GLSL = """
float hash(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x),
               mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}

float fbm(vec2 p) {
    return .54 * noise(p) + .28 * noise(p * 2.1 + 3.7)
           + .12 * noise(p * 4.5 - 8.1) + .06 * noise(p * 8.9 + 14.0);
}

vec3 sky(vec3 ray) {
    vec3 direction = normalize(ray);
    float elevation = max(0.0, direction.z);
    vec3 horizon = vec3(.78, .83, .84);
    vec3 blue = mix(horizon, vec3(.36, .61, .77), smoothstep(0.0, .54, elevation));
    vec2 cloud_uv = direction.xy / max(.07, direction.z + .08) * 1.7;
    float clouds = smoothstep(.54, .76, fbm(cloud_uv));
    blue = mix(blue, vec3(.92, .92, .87), clouds * .76);
    float azimuth = atan(direction.y, direction.x);
    float far_ridge = .028 + .055 * fbm(vec2(azimuth * 7 + 2, 14));
    float near_ridge = .023 + .062 * fbm(vec2(azimuth * 10 - 8, 7));
    blue = mix(blue, vec3(.53, .61, .62), 1.0 - smoothstep(far_ridge, far_ridge+.003, direction.z));
    float ridge_mask = 1.0 - smoothstep(near_ridge, near_ridge + .0025, direction.z);
    return mix(blue, vec3(.48, .55, .53), ridge_mask);
}
"""

GROUND_GLSL = """
out vec4 color;

float stripe(float d, float center, float width, float blur) {
    return 1.0 - smoothstep(width - blur, width + blur, abs(d - center));
}

void main() {
    vec2 pixel = vec2(gl_FragCoord.x, resolution.y - gl_FragCoord.y);
    vec3 ray = camera_rotation * vec3((pixel - principal) / focal, 1.0);
    float z = -camera_xyz.z / min(-.000001, ray.z);
    if (ray.z >= 0.0 || z > far_z) {
        color = vec4(sky(ray), 1.0);
        gl_FragDepth = 1.0;
        return;
    }

    vec2 p = camera_xyz.xy + z * ray.xy;
    float y_line = 17.0 * (1.0 - cos(p.x / 145.0)) + 2.2 * sin(p.x / 41.0);
    float slope = 17.0/145.0*sin(p.x/145.0) + 2.2/41.0*cos(p.x/41.0);
    float d = (p.y - y_line) * inversesqrt(1.0 + slope * slope);
    float blur = clamp(fwidth(d) * .75, .01, .25);
    float grain = noise(p * 74.0) * .55 + noise(p * 19.0) * .45;
    float terrain = fbm(p * .09) * .6 + noise(p * 2.0) * .4;
    vec3 grass = mix(vec3(.35, .37, .24), vec3(.58, .54, .37), terrain);
    vec3 rocks = mix(vec3(.38, .34, .28), vec3(.63, .58, .47), terrain);
    float verge = smoothstep(5.3, 6.8, abs(d)) * (1.0 - smoothstep(8.0, 14.0, abs(d)));
    vec3 land = mix(grass, rocks, verge * .86);

    float tire = exp(-16.0 * pow(abs(abs(d) - 1.85) - .74, 2.0));
    vec3 asphalt = vec3(.31, .32, .33) + .042 * (grain - .5)
                    + .055 * (noise(p * .19) - .5) - .021 * tire;
    float dash = 1.0 - smoothstep(2.75, 3.07, mod(p.x + 110.0, 10.8));
    float center = stripe(d, 0.0, .067, blur) * dash;
    float right = stripe(d, -3.7, .076, blur);
    float left = stripe(d, 3.7, .076, blur);
    asphalt = mix(asphalt, vec3(.83, .82, .76), max(center, right));
    asphalt = mix(asphalt, vec3(.88, .69, .23), left);
    vec3 surface = mix(land, asphalt, 1.0 - smoothstep(5.28, 5.32, abs(d)));
    float haze = 1.0 - exp(-z * .0022);
    surface = mix(surface, vec3(.59, .65, .62), haze);
    color = vec4(surface, 1.0);
    gl_FragDepth = depth_from_z(max(z, near_z));
}
"""

PROP_VERTEX = """
in vec3 point;
in vec3 tint;
out vec3 lit_color;
out float distance_z;

void main() {
    vec3 camera = transpose(camera_rotation) * (point - camera_xyz);
    float z = camera.z;
    vec2 signed_scale = vec2(2.0, -2.0) / resolution;
    vec2 clip_xy = signed_scale * (focal * camera.xy + principal * z) + vec2(-z, z);
    gl_Position = vec4(clip_xy, (far_z + near_z) * z / (far_z - near_z)
                      - 2.0 * near_z * far_z / (far_z - near_z), z);
    lit_color = tint;
    distance_z = z;
}
"""

SCREEN_VERTEX = """#version 330
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0, 1);
}
"""

LENS_FRAGMENT = """#version 330
uniform vec2 resolution;
uniform vec2 expanded_resolution;
uniform vec2 padding;
uniform vec2 focal;
uniform vec2 principal;
uniform vec3 radial;
uniform vec2 tangential;
uniform sampler2D source;
out vec4 color;

vec2 distort(vec2 p) {
    float r2 = dot(p, p);
    float scale = 1.0 + r2 * (radial.x + r2 * (radial.y + r2 * radial.z));
    float xy = 2.0 * p.x * p.y;
    return p * scale + vec2(
        tangential.x * xy + tangential.y * (r2 + 2.0 * p.x * p.x),
        tangential.x * (r2 + 2.0 * p.y * p.y) + tangential.y * xy
    );
}

void main() {
    vec2 p = vec2(gl_FragCoord.x, resolution.y - gl_FragCoord.y);
    vec2 target = (p - principal) / focal;
    vec2 undistorted = target;
    for (int i = 0; i < 10; ++i) undistorted += target - distort(undistorted);
    vec2 uv = (undistorted * focal + principal + padding) / expanded_resolution;
    color = texture(source, vec2(uv.x, 1.0 - uv.y));
}
"""

PROP_FRAGMENT = """
in vec3 lit_color;
in float distance_z;
out vec4 color;
void main() {
    float haze = 1.0 - exp(-distance_z * .0022);
    color = vec4(mix(lit_color, vec3(.59, .65, .62), haze), 1.0);
}
"""


def scenery() -> np.ndarray:
    """Original roadside rails, reflector posts and junipers."""
    vertices = []

    def triangle(a, b, c, rgb):
        vertices.extend((*p, *rgb) for p in (a, b, c))

    def quad(a, b, c, d, rgb):
        triangle(a, b, c, rgb)
        triangle(a, c, d, rgb)

    def box(center, half_dims, rgb):
        x, y, z = half_dims
        points = np.asarray(center) + [
            (-x, -y, -z),
            (x, -y, -z),
            (x, y, -z),
            (-x, y, -z),
            (-x, -y, z),
            (x, -y, z),
            (x, y, z),
            (-x, y, z),
        ]
        for indices, shade in (
            ((0, 1, 5, 4), 0.85),
            ((1, 2, 6, 5), 0.96),
            ((2, 3, 7, 6), 0.78),
            ((3, 0, 4, 7), 0.72),
            ((4, 5, 6, 7), 1.05),
        ):
            quad(*points[list(indices)], np.asarray(rgb) * shade)

    for side in (-1, 1):
        stations = np.arange(START_X, END_X, 4.0)
        rail_offset = side * (ROAD_LIMIT + 0.8)
        lower = road_points(stations, rail_offset, 0.60)
        upper = road_points(stations, rail_offset, 0.78)
        for i in range(len(stations) - 1):
            quad(lower[i], lower[i + 1], upper[i + 1], upper[i], (0.58, 0.61, 0.60))
            lip = np.array([0, side * 0.10, 0.028])
            quad(upper[i], upper[i + 1], upper[i + 1] + lip, upper[i] + lip, (0.76, 0.77, 0.74))
        for x in stations[::2]:
            box(road_points(x, rail_offset, 0.36), (0.07, 0.05, 0.36), (0.48, 0.49, 0.47))
        for x in stations[3::8]:
            post = road_points(x, side * (ROAD_LIMIT + 0.33), 0.37)
            box(post, (0.055, 0.084, 0.37), (0.89, 0.87, 0.78))
            box(post + [0, 0, 0.31], (0.059, 0.086, 0.043), (0.22, 0.25, 0.24))

    rng = np.random.default_rng(31)
    for side in (-1, 1):
        for x in rng.uniform(-30, 1000, 170):
            foot = road_points(x, side * rng.uniform(10, 63))
            height = rng.uniform(2.6, 8.7)
            radius = height * rng.uniform(0.13, 0.23)
            box(foot + [0, 0, 0.19 * height], (0.074, 0.082, 0.19 * height), (0.34, 0.28, 0.18))
            for layer in range(4):
                angle = np.linspace(0, 2 * np.pi, 9) + rng.uniform(0, 1)
                width = radius * (1 - 0.18 * layer)
                ring = foot + np.column_stack(
                    (
                        width * np.cos(angle),
                        width * np.sin(angle),
                        np.full(9, height * (0.24 + 0.15 * layer)),
                    )
                )
                tip = foot + [0, 0, height * (0.61 + 0.13 * layer)]
                for i in range(len(ring) - 1):
                    shade = rng.uniform(0.72, 1.13)
                    triangle(ring[i], ring[i + 1], tip, np.array([0.28, 0.38, 0.23]) * shade)
    return np.asarray(vertices, dtype="f4")


class RidgeCamera:
    """Render perspective imagery from the current AlpaSim optical pose."""

    def __init__(self, device_index: int) -> None:
        self.context = moderngl.create_standalone_context(backend="egl", device_index=device_index)
        self.ground_program = self.context.program(
            vertex_shader=SCREEN_VERTEX,
            fragment_shader="#version 330\n" + CAMERA_GLSL + SKY_GLSL + GROUND_GLSL,
        )
        self.prop_program = self.context.program(
            vertex_shader="#version 330\n" + CAMERA_GLSL + PROP_VERTEX,
            fragment_shader="#version 330\n" + PROP_FRAGMENT,
        )
        self.ground = self.context.vertex_array(self.ground_program, [])
        self.mesh = self.context.buffer(scenery().tobytes())
        self.props = self.context.vertex_array(
            self.prop_program, [(self.mesh, "3f 3f", "point", "tint")]
        )
        self.lens_program = self.context.program(
            vertex_shader=SCREEN_VERTEX, fragment_shader=LENS_FRAGMENT
        )
        self.lens = self.context.vertex_array(self.lens_program, [])
        self.context.depth_func = "<="
        self.target = None

    def render(self, pose: np.ndarray, camera) -> np.ndarray:
        size = (camera.resolution_w, camera.resolution_h)
        p = camera.opencv_pinhole_param
        if camera.WhichOneof("camera_param") != "opencv_pinhole_param":
            raise ValueError("Ridge Road supports the VaVAM OpenCV pinhole camera")
        if any(p.radial_coeffs[3:]) or any(p.thin_prism_coeffs):
            raise ValueError("Ridge Road supports standard Brown pinhole distortion")
        padding = tuple(int(w * 0.17) for w in size)
        expanded = tuple(w + 2 * pad for w, pad in zip(size, padding, strict=True))
        if self.target is None or self.target.size != size:
            if self.target is not None:
                self.target.release()
                self.world.release()
                self.world_depth.release()
                self.world_pixels.release()
            self.target = self.context.simple_framebuffer(size, components=3)
            self.world_pixels = self.context.texture(expanded, 3)
            self.world_pixels.repeat_x = self.world_pixels.repeat_y = False
            self.world_depth = self.context.depth_renderbuffer(expanded)
            self.world = self.context.framebuffer(self.world_pixels, self.world_depth)
        self.world.use()
        self.world.clear(depth=1.0)
        self.context.enable(moderngl.DEPTH_TEST)
        basis = pose[:3, :3].T.astype("f4").tobytes()
        focal = (p.focal_length_x, p.focal_length_y)
        for prog in (self.ground_program, self.prop_program):
            prog["resolution"] = expanded
            prog["focal"] = focal
            prog["principal"] = (p.principal_point_x + padding[0], p.principal_point_y + padding[1])
            prog["camera_rotation"].write(basis)
            prog["camera_xyz"] = tuple(pose[:3, 3])
        self.ground.render(vertices=3)
        self.props.render()
        self.target.use()
        self.context.disable(moderngl.DEPTH_TEST)
        self.world_pixels.use()
        self.lens_program["resolution"] = size
        self.lens_program["expanded_resolution"] = expanded
        self.lens_program["padding"] = padding
        self.lens_program["focal"] = focal
        self.lens_program["principal"] = (p.principal_point_x, p.principal_point_y)
        self.lens_program["radial"] = (*p.radial_coeffs, 0, 0, 0)[:3]
        self.lens_program["tangential"] = (*p.tangential_coeffs, 0, 0)[:2]
        self.lens.render(vertices=3)
        pixels = self.target.read(components=3, alignment=1)
        return np.frombuffer(pixels, dtype=np.uint8).reshape(size[1], size[0], 3)[::-1]
