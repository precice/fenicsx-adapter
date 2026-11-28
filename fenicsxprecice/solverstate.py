from __future__ import annotations

from dolfinx import fem


class SolverState:
    def __init__(self, u: fem.Function, t: float, n: int) -> None:
        """
        Solver state consists of a value u, associated time t and the timestep n

        Parameters
        ----------
        u : Object of class dolfinx.functions.function.Function
            FEniCSx function related to the field during each coupling iteration.
        t : double
            Time stamp.
        n : int
            Iteration number.
        """
        self.u: fem.Function = u
        self.t: float = t
        self.n: int = n

    def get_state(self) -> tuple[fem.Function, float, int]:
        """
        Returns the state variables value u, associated time t and timestep n

        Returns
        -------
        u : Object of class dolfinx.functions.function.Function
            A copy of FEniCSx function related to the field during each coupling iteration.
        t : double
            Time stamp.
        n : int
            Iteration number.
        """
        return self.u.copy(), self.t, self.n

    def print_state(self) -> None:
        u, t, n = self.get_state()
        print("u={u}, t={t}, n={n}".format(u=u, t=t, n=n))
