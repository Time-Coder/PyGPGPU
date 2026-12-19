from pygf import point3f
import math
from pygpgpu import rt


class Sphere:

    def __init__(self, center: point3f, radius: float):
        self.center = center
        self.radius = float(radius)

    def bounds(self):
        r = self.radius
        return ((self.center[0] - r, self.center[1] - r, self.center[2] - r),
                (self.center[0] + r, self.center[1] + r, self.center[2] + r))

    def intersect(self, ray):
        ox: float = self.center[0] - ray.origin[0]
        oy: float = self.center[1] - ray.origin[1]
        oz: float = self.center[2] - ray.origin[2]
        dx: float = ray.direction[0]
        dy: float = ray.direction[1]
        dz: float = ray.direction[2]
        a: float = dx * dx + dy * dy + dz * dz
        if a <= 0.0:
            return None
        h: float = ox * dx + oy * dy + oz * dz
        c: float = ox * ox + oy * oy + oz * oz - self.radius ** 2

        discriminant: float = h**2 - a*c
        if discriminant < 0:
            return None

        sqrtd: float = math.sqrt(discriminant)

        root: float = (h - sqrtd)/a
        if root < ray.tmin or root > ray.tmax:
            root = (h + sqrtd) / a
            if root < ray.tmin or root > ray.tmax:
                return None

        t = root
        nx: float = (ox + dx * t) / self.radius
        ny: float = (oy + dy * t) / self.radius
        nz: float = (oz + dz * t) / self.radius
        return rt.PrimHit(t=t, normal=(nx, ny, nz), uv=(0.5, 0.5))

    def any_hit(self, ray):
        return self.intersect(ray) is not None
