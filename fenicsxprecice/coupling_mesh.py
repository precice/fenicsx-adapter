from __future__ import annotations

from collections.abc import Callable, Mapping
from dolfinx import fem
import numpy as np
import numpy.typing as npt


class CouplingMesh:

    def __init__(
        self,
        mesh_name: str,
        coupling_boundary: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.bool_]],
        read_fields: Mapping[str, fem.FunctionSpace] | None = None,
        write_fields: Mapping[str, fem.Function | fem.FunctionSpace] | None = None,
    ) -> None:
        """

        Args:
            mesh_name (string): Name of the mesh
            coupling_boundary (function): function describing the coupling boundary
            read_fields (dict, optional): A dict mapping a read data field name to a function space. Defaults to None.
            write_fields (dict, optional): A dict mapping a write data field name to a function or function space. Defaults to None.
        """
        self._mesh_name: str = mesh_name
        self._coupling_boundary: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.bool_]] = coupling_boundary
        self._read_fields: dict[str, fem.FunctionSpace] | None = (
            dict(read_fields) if read_fields is not None else None
        )
        self._write_fields: dict[str, fem.Function | fem.FunctionSpace] | None = (
            dict(write_fields) if write_fields is not None else None
        )

    def get_name(self) -> str:
        return self._mesh_name

    def get_coupling_boundary(self) -> Callable[[npt.NDArray[np.float64]], npt.NDArray[np.bool_]]:
        return self._coupling_boundary

    def get_read_fields(self) -> dict[str, fem.FunctionSpace] | None:
        return self._read_fields

    def get_write_fields(self) -> dict[str, fem.Function | fem.FunctionSpace] | None:
        return self._write_fields
