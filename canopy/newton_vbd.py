"""Optional Newton VBD solver for the live harness and the benchmark."""

import math

import numpy as np

from .base import Canopy


class NewtonCloth:
    def __init__(self, scene, *, device="cpu", iterations=4, margin=0.0001,
                 gap=0.004, warmup_dt=None):
        import newton
        import warp as wp

        self.scene = scene
        wp.init()
        wp.set_device(device)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0., 0., 0.))
        # Build constitutive geometry from the flat mesh. Apply the folded
        # positions only to the simulation state, after finalization.
        builder.add_cloth_mesh(
            pos=wp.vec3(0.), rot=wp.quat_identity(), scale=1., vel=wp.vec3(0.),
            vertices=scene.rest_positions, indices=scene.triangles.ravel(),
            density=scene.material.surface_density,
            tri_ke=500., tri_ka=300., tri_kd=0., tri_drag=0., tri_lift=0.,
            edge_ke=0.01, edge_kd=0.,
        )
        for index in scene.pinned_indices:
            builder.particle_mass[index] = 0.
            builder.particle_flags[index] &= ~newton.ParticleFlags.ACTIVE
        builder.color()

        model = builder.finalize(device=device)
        model.soft_contact_ke = 2e4
        model.soft_contact_kd = 0.
        model.soft_contact_mu = 0.
        self.solver = newton.solvers.SolverVBD(
            model, iterations=iterations, particle_enable_self_contact=True,
            particle_self_contact_margin=margin, particle_self_contact_gap=gap,
            particle_topological_contact_filter_threshold=1,
            particle_vertex_contact_buffer_size=512,
            particle_edge_contact_buffer_size=512,
        )
        self.current, self.next = model.state(), model.state()
        self.control = model.control()
        initial = scene.initial_positions.astype(np.float32)
        self.current.particle_q.assign(initial)
        self.next.particle_q.assign(initial)
        if warmup_dt is not None:
            # Exclude kernel compilation and warm-up from benchmark timings.
            self.solver.step(self.current, self.next, self.control, None, warmup_dt)
            self.solver.reset(self.current, flags=0)
            self.current.particle_q.assign(initial)
            self.current.particle_qd.zero_()
            self.current.clear_forces()
        self.solver.rebuild_bvh(self.current)
        wp.synchronize_device(device)
        self.positions = self.current.particle_q.numpy()
        self.velocities = self.current.particle_qd.numpy()
        self.time = 0.
        self.steps = 0
        self.version = f"Newton {newton.__version__}, Warp {wp.__version__}"

    def step(self, dt):
        self.velocities *= math.exp(-self.scene.material.damping * dt)
        self.current.particle_qd.assign(self.velocities)
        # Same wind and gravity as the project. Newton's internal gravity and
        # aerodynamic coefficients are turned off to avoid applying them twice.
        forces = self.scene.external_forces(self.positions, self.velocities, self.time)
        self.current.particle_f.assign(forces.astype(np.float32))
        rebuild_every = max(1, round(1 / (6 * dt)))
        if self.steps and self.steps % rebuild_every == 0:
            self.solver.rebuild_bvh(self.current)
        self.solver.step(self.current, self.next, self.control, None, dt)
        self.current, self.next = self.next, self.current
        self.positions = self.current.particle_q.numpy()
        self.velocities = self.current.particle_qd.numpy()
        self.time += dt
        self.steps += 1


class NewtonVBDCanopy(Canopy):
    """Run Newton live with the harness wind controls, mesh, and fixed pins."""

    def __init__(self, scene):
        super().__init__(scene)
        self.cloth = NewtonCloth(scene)

    def _step(self, dt):
        self.cloth.step(dt)
        self.positions[:] = self.cloth.positions
        self.velocities[:] = self.cloth.velocities
