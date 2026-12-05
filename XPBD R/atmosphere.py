"""A coherent wind field in world metres and simulation seconds."""

import taichi as ti


AIR_DENSITY = 1.225


@ti.func
def air_velocity(position, seconds, strength):
    height = ti.max(0.0, position.y)
    shear = 1.2 + 2.2 * (1.0 - ti.exp(-height / 50.0))
    air = ti.Vector([shear, 0.0, 0.6])
    # Each gust's direction is perpendicular to its wave vector. The waves
    # travel with time and vary over tens of metres, so nearby points agree.
    air += ti.Vector([0.7, -0.45, -1.0]) * ti.sin(
        ti.Vector([0.105, 0.070, 0.042]).dot(position) - 0.44 * seconds
    )
    air += ti.Vector([0.8, 0.46, 0.0]) * ti.sin(
        ti.Vector([0.061, -0.106, 0.146]).dot(position) - 0.31 * seconds + 1.7
    )
    air += ti.Vector([0.48, 0.35, -0.1065]) * ti.sin(
        ti.Vector([0.0, 0.035, 0.115]).dot(position) - 0.19 * seconds + 0.8
    )
    return strength * air


@ti.kernel
def sample_air(
    position: ti.types.vector(3, ti.f32), seconds: ti.f32, strength: ti.f32,
) -> ti.types.vector(3, ti.f32):
    return air_velocity(position, seconds, strength)
