"""Simulation helpers shared by all codes"""

from __future__ import annotations

import math

from . import plot as _plot

_BASE_DOC = """Simulation base class: C++ simulation extended with species tracking,
run() and the energy history (see zpic._shared.simulation)"""

def simulation_base(core_simulation):
    """Base class for the Simulation class of a code: the C++ simulation
    class `core_simulation` extended with the Python side features (species
    tracking, run(), energy history)

    Use as `class Simulation(simulation_base(_core.Simulation))`; the derived
    __init__ must call _init_base() after the C++ constructor.

    @note This is a single inheritance chain rather than a mixin class
          (`class Simulation(Mixin, _core.Simulation)`), since nanobind only
          accepts Python mixins alongside a nanobind base from version 3.1
    """

    class SimulationBase(core_simulation):
        __doc__ = _BASE_DOC
        __qualname__ = "SimulationBase"
        # Module of the code (zpic.<backend>.<code>), not its _core extension
        __module__ = core_simulation.__module__.rpartition(".")[0] or core_simulation.__module__

        def _init_base(self, species, moving_window = False):
            self._species = []
            self._moving_window = False
            self.energy_history = []
            for sp in (species or []):
                self.add_species(sp)
            if moving_window:
                self.set_moving_window()

        def add_species(self, species):
            """Add a particle species to the simulation"""
            if species.initialized:
                raise ValueError(f"species {species.name!r} already belongs to a simulation")
            super().add_species(species)
            self._species.append(species)

        @property
        def species(self):
            """Simulation species"""
            return tuple(self._species)

        def get_species(self, name):
            """Get species by name"""
            for sp in self._species:
                if sp.name == name:
                    return sp
            raise KeyError(name)

        def set_moving_window(self):
            """Turn on the moving window. Call after adding all species and
            before the first iteration"""
            super().set_moving_window()
            self._moving_window = True

        @property
        def moving_window(self):
            """True if the moving window is active"""
            return self._moving_window

        def step(self):
            """Advance 1 iteration (using the moving window if active)"""
            if self._moving_window:
                self.advance_mov_window()
            else:
                self.advance()

        def run(self, tmax, *, diag = None, every = None, energy_every = None, progress = False):
            """Advance the simulation up to time tmax

            Parameters
            ----------
            tmax : float
                Final simulation time
            diag : callable, optional
                Function called as diag(sim) every `every` iterations (and at the end)
            every : int, optional
                Interval (iterations) for calling diag
            energy_every : int, optional
                Interval (iterations) for recording the energy history, see
                energy_history and plot_energy()
            progress : bool, optional
                Print progress information
            """
            nmax = int(math.ceil(tmax / self.dt - 1e-6))
            n0 = self.iter
            while self.iter < nmax:
                if energy_every and self.iter % energy_every == 0:
                    self.energy_history.append(self.energy())
                if diag is not None and every and self.iter % every == 0:
                    diag(self)
                if progress and (self.iter - n0) % max(1, (nmax - n0) // 10) == 0:
                    print(f"n = {self.iter}, t = {self.t:g}")
                self.step()
            if energy_every:
                self.energy_history.append(self.energy())
            if diag is not None:
                diag(self)
            if progress:
                print(f"Simulation completed at n = {self.iter}, t = {self.t:g}")

        def _field_energy(self):
            """Field energy, (E, B). Overridden by codes with several modes"""
            ene_E, ene_B = self.emf.get_energy()
            return sum(ene_E), sum(ene_B)

        def energy(self):
            """Energy diagnostic, as a dict"""
            e = { "iter": self.iter, "t": self.t }
            for sp in self._species:
                e[sp.name] = sp.energy
            e["E"], e["B"] = self._field_energy()
            e["total"] = sum(v for k, v in e.items() if k not in ("iter", "t"))
            return e

        def energy_info(self):
            """Print energy diagnostic"""
            print(super().energy_info(), end = "")

        plot_energy = _plot.plot_energy

    return SimulationBase
