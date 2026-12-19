from pygf import color3f, normalize, mix, vector3f, point3f
from utils import rand_vector3f_hemisphere
import math
from pygpgpu import rt


class Scene:

    def __init__(self):
        self.primitives: list[object] = []
        self.rt_scene: rt.Scene = rt.Scene([])

    def clear(self):
        self.primitives.clear()
        self.rt_scene = rt.Scene([])

    def add(self, object):
        self.primitives.append(object)
        self.rt_scene = rt.Scene([rt.Instance(item) for item in self.primitives])

    def ray_color(self, ray: rt.Ray, depth: int)->color3f:
        # The walk's minimum hit distance is 0.01, not 0: a bounce ray leaves the
        # surface from a point ON it, and an interval starting at 0 accepts the
        # surface itself as an immediate hit (the book's shadow acne) -- the walk
        # then ping-pongs on its own surface and every pixel comes home dark. The
        # book's 0.001 is sized for its cosine-weighted sampler; the uniform
        # sampler this example uses produces grazing bounces that re-hit within
        # a millimetre, so the floor sits at a centimetre.
        weight: float = 1.0
        current_ray = ray
        current_ray.tmin = 0.01
        current_ray.tmax = math.inf
        for bounce in range(depth):
            hit = self.rt_scene.trace(current_ray)
            if not hit:
                unit_dir = normalize(vector3f(current_ray.direction[0],
                                              current_ray.direction[1],
                                              current_ray.direction[2]))
                sky_weight = 0.5 * (unit_dir.y + 1.0)
                return weight * mix(color3f(1), color3f(0.5, 0.7, 1.0), sky_weight)
            normal: vector3f = vector3f(hit.normal[0], hit.normal[1], hit.normal[2])
            direction: vector3f = rand_vector3f_hemisphere(normal)
            position: point3f = point3f(hit.position[0], hit.position[1], hit.position[2])
            current_ray.origin = position
            current_ray.direction = direction
            weight = 0.5 * weight
        return color3f(0)
