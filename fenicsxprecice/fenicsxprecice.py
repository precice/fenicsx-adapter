"""
FEniCSx - preCICE Adapter. API to help users couple FEniCS with other solvers using the preCICE library.
:raise ImportError: if PRECICE_ROOT is not defined
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NoReturn
import numpy as np
import numpy.typing as npt
from .config import Config
import logging
import precice
from .adapter_core import FunctionType, CouplingMode, Vertices, CouplingBoundaryInterpolation
from .adapter_core import determine_function_type, convert_fenicsx_to_precice, convert_fenicsx_to_precice_cached, get_fenicsx_interpolation_points, interpolate_boundary_function
from .solverstate import SolverState
from .coupling_mesh import CouplingMesh
from dolfinx import fem
from mpi4py import MPI

logger = logging.getLogger(__name__)
logger.setLevel(level=logging.INFO)


class Adapter:
    """
    This adapter class provides an interface to the preCICE coupling library for setting up a coupling case which has
    FEniCSx as a participant.
    The user can create and manage a dolfinx.UserExpression and/or dolfinx.PointSource at the coupling boundary.
    Reading data from preCICE and writing data to preCICE is also managed via functions of this class.
    If the user wants to perform implicit coupling then a steering mechanism for checkpointing is also provided.

    For more information on setting up a coupling case using dolfinx.UserExpression at the coupling boundary please have
    a look at this tutorial:
    TODO

    For more information on setting up a coupling case using dolfinx.PointSource at the coupling boundary please have a
    look at this tutorial:
    TODO

    NOTE: dolfinx.PointSource use only works in serial
    """

    def __init__(
        self,
        mpi_comm: MPI.Comm,
        adapter_config_filename: str = 'precice-adapter-config.json',
        boundary_processing_mode: CouplingBoundaryInterpolation = CouplingBoundaryInterpolation.ADAPTER,
        digit_cutoff: int = 25,
    ) -> None:
        """
        Constructor of Adapter class.

        Parameters
        ----------
        mpi_comm : mpi4py.MPI.Intercomm
            Communicator used by the adapter. Should be the same one used by FEniCSx, usually MPI.COMM_WORLD
        adapter_config_filename : string
            Name of the JSON adapter configuration file (to be provided by the user)
        boundary_processing_mode: CoulpingBoundaryInterpolation
            If set to ADAPTER, the user lets the adapter take care of defining the preCICE mesh and updating the coupling boundary functions.
            If set to USER, the user needs to define the preCICE mesh and gets raw data from preCICE
        digit_cutoff: int
            Specifies at which decimal place the coordinates are rounded. If boundary_processing_mode is set to USER, this variable is ignored
        """

        self._config: Config = Config(adapter_config_filename)

        # Setup up MPI communicator
        self._comm: MPI.Comm = mpi_comm

        # set boundary processing mode
        self.boundary_proc_mode: CouplingBoundaryInterpolation = boundary_processing_mode

        self._participant: precice.Participant = precice.Participant(
            self._config.get_participant_name(),
            self._config.get_config_file_name(),
            self._comm.Get_rank(),
            self._comm.Get_size()
        )

        # FEniCSx related quantities
        self._read_function_spaces: dict[str, fem.FunctionSpace] = {}  # initialized later
        self._write_function_spaces: dict[str, fem.FunctionSpace] = {}  # initialized later

        # coupling mesh related quantities
        self._fenicsx_vertices: dict[str, Vertices] = {}
        # for ADAPTER interpolation
        self._interpolation_cells: dict[str, npt.NDArray[np.int32]] = {}
        self._precice_vertex_ids: dict[str, npt.NDArray[np.int_]] = {}
        self._values_to_send: dict[str, dict[int, set[tuple[float, ...]]]] = {}
        self._digit_cutoff: int = digit_cutoff

        # read data related quantities (read data is read from preCICE and applied in FEniCSx)
        # stores whether read function is scalar or vector valued
        self._read_function_types: dict[str, FunctionType] = {}
        # stores whether write function is scalar or vector valued
        self._write_function_types: dict[str, FunctionType] = {}

        # Solver state used by the Adapter internally to handle checkpointing
        self._checkpoint: SolverState | None = None

        # Necessary bools for enforcing proper control flow / warnings to user
        self._first_advance_done: bool = False

        # Determine type of coupling in initialization
        self._coupling_types: dict[str, CouplingMode] = {}

        # Problem dimension in FEniCSx
        self._fenicsx_dims: int | None = None
        self._empty_rank: bool = True

        # Caching to avoid recomputation
        self._conversion_cache: dict[str, dict[str, list[Any]]] = {}  # initialized later

    def get_point_sources(self, data: Any) -> NoReturn:
        raise Exception("PointSources are not implemented for the FEniCSx adapter.")

    def read_data(
        self,
        mesh_name: str,
        read_data_name: str,
        dt: float,
        boundary_function: fem.Function | None = None,
    ) -> dict[tuple[float, ...], Any] | None:
        """
        Read data from preCICE. Data is generated depending on the type of the read function (Scalar or Vector).
        For a scalar read function the data is a numpy array with shape (N) where N = number of coupling vertices
        For a vector read function the data is a numpy array with shape (N, D) where
        N = number of coupling vertices and D = dimensions of FEniCSx setup

        Note: For quasi 2D-3D coupled simulation (FEniCSx participant is 2D) the Z-component of the data and vertices
        is deleted.

        Parameters
        ----------
        dt :
            offset within time window
        mesh_name:
            Specifies for which mesh the data shall be read
        boundary_function:
            If boundary_processing_mode is set to ADAPTER, this function updates boundary_function directly.
            If set to USER, boundary_function is ignored

        Returns
        -------
        data : dict_like
            The coupling data. A dictionary containing nodal data with vertex coordinates as key and associated data as
            value.
        """
        self.start_profiling_section("fenicsxprecice.read_data")
        assert (self._coupling_types[mesh_name] is CouplingMode.UNI_DIRECTIONAL_READ_COUPLING or
                CouplingMode.BI_DIRECTIONAL_COUPLING)

        read_data: dict[tuple[float, ...], Any] | None = None

        if not self._empty_rank:
            raw_read_data = self._participant.read_data(
                mesh_name,
                read_data_name,
                self._precice_vertex_ids[mesh_name],
                dt
            )
            coords = self._fenicsx_vertices[mesh_name].get_coordinates()
            assert coords is not None
            read_data = {
                tuple(key): value for key,
                value in zip(
                    coords,
                    raw_read_data)}

        else:
            pass

        if self.boundary_proc_mode is CouplingBoundaryInterpolation.ADAPTER:
            assert isinstance(boundary_function, fem.Function)
            interpolate_boundary_function(
                read_data,
                self._read_function_types[mesh_name],
                self._values_to_send[mesh_name],
                boundary_function,
                self._interpolation_cells[mesh_name],
                self._comm,
                self._empty_rank,
                self._digit_cutoff)
            self.stop_last_profiling_section()
            return None
        else:
            self.stop_last_profiling_section()
            return read_data

    def read_data_at_coordinates(
        self,
        mesh_name: str,
        read_data_name: str,
        coordinates: npt.NDArray[np.float64] | Sequence[Sequence[float]],
        dt: float,
    ) -> dict[tuple[float, ...], Any] | None:
        """
        Read data from preCICE at specified coordinates. This function uses the just-in-time mapping of preCICE.

        Parameters
        ----------
            mesh_name: Specifies for which mesh the data is read
            read_data_name: Specifies the data name of the mesh
            coordinates: List of coordinates where preCICE reads the data
            dt: offset within time window

        Returns
        -------
            dict: Returns a dict of coordinates as key and read data as value
        """
        self.start_profiling_section("fenicsxprecice.read_data_at_coordinates")
        read_data: dict[tuple[float, ...], Any] | None = None

        if not self._empty_rank:
            raw_read_data = self._participant.map_and_read_data(
                mesh_name,
                read_data_name,
                coordinates,
                dt
            )

            read_data = {
                tuple(key): value for key, value in zip(coordinates, raw_read_data)
            }

        else:
            pass

        self.stop_last_profiling_section()
        return read_data

    def write_data(self, mesh_name: str, write_data_name: str, write_function: fem.Function) -> None:
        """
        Writes data to preCICE. Depending on the dimensions of the simulation (2D-3D Coupling, 2D-2D coupling or
        Scalar/Vector write function) write_data is first converted into a format needed for preCICE.

        Parameters
        ----------
        write_function : Object of class dolfinx.functions.function.Function
            A FEniCSx function consisting of the data which this participant will write to preCICE in every time step.
        mesh_name :
            Specifies the mesh from which the data is written
        """
        if self._empty_rank:
            return
        else:  # to avoid unnecessary profiling sections for ranks that do not write data
            self.start_profiling_section("fenicsxprecice.write_data")

        assert (self._coupling_types[mesh_name] is CouplingMode.UNI_DIRECTIONAL_WRITE_COUPLING or
                CouplingMode.BI_DIRECTIONAL_COUPLING)

        w_func = write_function.copy()

        # Check that the function provided lives on the same function space provided during initialization
        assert self._write_function_types[mesh_name] == determine_function_type(w_func)
        assert write_function.function_space == self._write_function_spaces[mesh_name]

        write_function_type = determine_function_type(write_function)
        assert write_function_type in list(FunctionType)
        if mesh_name in self._conversion_cache:
            write_data = convert_fenicsx_to_precice_cached(write_function, self._conversion_cache[mesh_name])
        else:
            coords = self._fenicsx_vertices[mesh_name].get_coordinates()
            assert coords is not None
            write_data, self._conversion_cache[mesh_name] = convert_fenicsx_to_precice(
                write_function,
                coords,
                self._digit_cutoff)

        self.stop_last_profiling_section()

        self._participant.write_data(
            mesh_name,
            write_data_name,
            self._precice_vertex_ids[mesh_name],
            write_data
        )

    def write_data_at_coordinates(
        self,
        mesh_name: str,
        write_data_name: str,
        coordinates: npt.NDArray[np.float64],
        write_function: fem.Function,
    ) -> None:
        """
        Writes data to preCICE at the given coordinates with the just-in-time mapping of preCICE.

        Parameters
        ----------
            mesh_name: Name of the mesh that is written to
            write_data_name: Name of the data field that is written
            coordinates: A list of coordinates that defines where write_function is evaluated
            write_function: The function whose values at the given coordinates will be written
        """
        self.start_profiling_section("fenicsxprecice.write_data_at_coordinates")

        if self._empty_rank:
            return

        write_function_type = determine_function_type(write_function)
        assert write_function_type in list(FunctionType)
        write_data, _ = convert_fenicsx_to_precice(write_function, coordinates, self._digit_cutoff)

        self.stop_last_profiling_section()

        self._participant.write_and_map_data(mesh_name, write_data_name, coordinates, write_data)

    def validate_function_space(
        self,
        function_objects: Mapping[str, fem.Function | fem.FunctionSpace | None] | None,
        mesh_name: str,
        check_if_condition: bool,
    ) -> fem.FunctionSpace | None:
        """
        Validates that all function objects provided by the user are either of type dolfinx.Function or
        dolfinx.FunctionSpace and that all function objects are defined using the same function space.

        Parameters
        ----------
        function_objects: a dict of Function and FunctionSpace
        mesh_name: Name of the mesh
        check_if_condition: Whether to check the function space condition

        Returns
        -------
        function_space : Object of class dolfinx.functions.functionspace.FunctionSpace
            The function space on which all functions provided by the user are defined.
        """
        self.start_profiling_section("fenicsxprecice.validate_function_space")

        # get first and extract function space
        function_space: fem.FunctionSpace | None = None
        if function_objects is None:
            return None
        else:
            f = list(function_objects.values())[0]
            if check_if_condition and isinstance(f, fem.Function):
                function_space = f.function_space
            # preCICE will use default zero values for initialization.
            elif isinstance(f, fem.FunctionSpace):
                function_space = f
            elif f is None:
                pass
            else:
                if check_if_condition:
                    raise Exception("A given object in {} is neither of type dolfinx.functions.function.Function or "
                                    "dolfinx.functions.functionspace.FunctionSpace".format(mesh_name))
                else:
                    raise Exception(
                        "A given object of {} is not of type dolfinx.functions.functionspace.FunctionSpace".format(mesh_name))

        if function_space is None and len(function_objects) > 1:
            raise Exception("Invalid argument provided: At least one write function space is defined as None,"
                            "but the number of given write functions was {}."
                            "If no write function want to be used on mesh {}, set"
                            "the write function object array to None instead!".format(len(function_objects), mesh_name))

        for fun in function_objects:
            func = function_objects[fun]
            if check_if_condition and isinstance(func, fem.Function):
                assert func.function_space == function_space
            elif isinstance(func, fem.FunctionSpace):
                assert func == function_space
            else:
                if check_if_condition:
                    raise Exception("A given object in {} is neither of type dolfinx.functions.function.Function or "
                                    "dolfinx.functions.functionspace.FunctionSpace".format(mesh_name))
                else:
                    raise Exception(
                        "A given object of {} is not of type dolfinx.functions.functionspace.FunctionSpace".format(mesh_name))

        self.stop_last_profiling_section()
        return function_space

    def initialize(
        self,
        coupling_meshes: Sequence[CouplingMesh],
        precice_meshes: Sequence[Mapping[int, npt.NDArray[np.float64] | Sequence[float]]] | None = None,
    ) -> None:
        """
        Initializes the coupling and sets up the mesh where coupling happens in preCICE.

        Parameters
        ----------
        coupling_meshes:
            A list of coupling meshes of the class CouplingMesh.
        precice_meshes:
            A list of dicts containing the definition of preCICE meshes for each CouplingMesh.
            A preCICE mesh is defined by a list of coordinates that from/to which preCICE maps write/read data.
            This parameter is ignored if boundary_proc_mode is ADAPTER
        """
        self.start_profiling_section("fenicsxprecice.initialize")

        if self.boundary_proc_mode == CouplingBoundaryInterpolation.USER:
            assert precice_meshes is not None
            assert len(precice_meshes) == len(
                coupling_meshes), "precice_meshes must have the same number of entries as coupling_meshes"

        for idx, c_mesh in enumerate(coupling_meshes):
            mesh_name = c_mesh.get_name()
            # check if all function spaces (read amd write are equal each) and get the function space
            write_function_space = self.validate_function_space(
                c_mesh.get_write_fields(), mesh_name, check_if_condition=True)
            read_function_space = self.validate_function_space(
                c_mesh.get_read_fields(), mesh_name, check_if_condition=False)

            function_space: fem.FunctionSpace
            if read_function_space is None and write_function_space:
                self._coupling_types[mesh_name] = CouplingMode.UNI_DIRECTIONAL_WRITE_COUPLING
                assert self._config.get_write_data_names(mesh_name)  # error if empty array or None
                print("Participant {} is write-only participant".format(self._config.get_participant_name()))
                function_space = write_function_space
            elif read_function_space and write_function_space is None:
                self._coupling_types[mesh_name] = CouplingMode.UNI_DIRECTIONAL_READ_COUPLING
                assert self._config.get_read_data_names(mesh_name)  # error if empty array or None
                print("Participant {} is read-only participant".format(self._config.get_participant_name()))
                function_space = read_function_space
            elif read_function_space and write_function_space:
                self._coupling_types[mesh_name] = CouplingMode.BI_DIRECTIONAL_COUPLING
                assert self._config.get_read_data_names(mesh_name) and self._config.get_write_data_names(mesh_name)
                function_space = read_function_space
            elif read_function_space is None and write_function_space is None:
                raise Exception(
                    "Neither read_function_space nor write_function_space for {} is provided."
                    "Please provide a write_object if this participant is used in one-way coupling"
                    "and only writes data. Please provide a read_function_space if this participant"
                    "is used in one-way coupling and only reads data. If two-way coupling is"
                    "implemented then both read_function_space and write_object need to be provided.".format(mesh_name))
            else:
                raise Exception(
                    "Incorrect read and write function space combination provided for {}. Please check input "
                    "parameters in initialization".format(mesh_name))

            coupling_type = self._coupling_types[mesh_name]
            if coupling_type is CouplingMode.UNI_DIRECTIONAL_READ_COUPLING or \
                    coupling_type is CouplingMode.BI_DIRECTIONAL_COUPLING:
                assert read_function_space is not None
                self._read_function_types[mesh_name] = determine_function_type(read_function_space)
                self._read_function_spaces[mesh_name] = read_function_space

            if coupling_type is CouplingMode.UNI_DIRECTIONAL_WRITE_COUPLING or \
                    coupling_type is CouplingMode.BI_DIRECTIONAL_COUPLING:
                assert write_function_space is not None
                # Ensure that function spaces of read and write functions are defined using the same mesh
                self._write_function_types[mesh_name] = determine_function_type(write_function_space)
                self._write_function_spaces[mesh_name] = write_function_space

            # Set dimension of the problem (assumed to be equal across all meshes)
            self._fenicsx_dims = function_space.mesh.geometry.dim

            if self.boundary_proc_mode == CouplingBoundaryInterpolation.ADAPTER:
                coords, cells, self._values_to_send[mesh_name] = get_fenicsx_interpolation_points(
                    function_space, c_mesh.get_coupling_boundary(), self._comm, self._digit_cutoff)
                ids = np.arange(len(coords))
                self._interpolation_cells[mesh_name] = cells
            else:
                assert precice_meshes is not None
                ids = np.array(list(precice_meshes[idx].keys()))
                coords = np.array(list(precice_meshes[idx].values()))
            self._fenicsx_vertices[mesh_name] = Vertices()
            self._fenicsx_vertices[mesh_name].set_ids(ids)
            self._fenicsx_vertices[mesh_name].set_coordinates(coords)

            if len(coords) > 0:
                # Set up mesh in preCICE
                if self._fenicsx_dims == 2:
                    self._precice_vertex_ids[mesh_name] = self._participant.set_mesh_vertices(
                        mesh_name, coords[:, :2])  # give preCICE only 2D coordinates
                else:
                    self._precice_vertex_ids[mesh_name] = self._participant.set_mesh_vertices(
                        mesh_name, coords)

            if ids.size > 0:
                self._empty_rank = False
            else:
                print("Rank {} has no part of coupling boundary.".format(self._comm.Get_rank()))

            # Ensure that function spaces of read and write functions use the same mesh
            if coupling_type is CouplingMode.BI_DIRECTIONAL_COUPLING:
                assert write_function_space is not None
                assert (self._read_function_spaces[mesh_name].mesh is write_function_space.mesh
                        ), "read_function_space and write_object need to be defined using the same mesh"

            if self._fenicsx_dims != self._participant.get_mesh_dimensions(mesh_name):
                raise Exception("Dimension of preCICE setup and FEniCSx do not match")

            if self._participant.requires_initial_data():
                write_fields = c_mesh.get_write_fields()
                if write_fields is not None:
                    for write_data_name in write_fields:
                        write_function = write_fields[write_data_name]
                        if not isinstance(write_function, fem.Function):
                            raise Exception(
                                "preCICE requires you to write initial data. Please provide a write_function to initialize(...)")
                        self.write_data(mesh_name, write_data_name, write_function)

        self.stop_last_profiling_section()
        self._participant.initialize()

    def store_checkpoint(self, payload: fem.Function, t: float, n: int) -> None:
        """
        Defines an object of class SolverState which stores the current state of the variable and the time stamp.

        Parameters
        ----------
        payload : FEniCSx Function
            Current state of the physical variable of interest for this participant.
        t : double
            Current simulation time.
        n : int
            Current time window (iteration) number.
        """
        if self._first_advance_done:
            assert (self.is_time_window_complete())

        logger.debug("Store checkpoint")
        my_u = payload.copy()
        # making sure that the FEniCSx function provided by user is not directly accessed by the Adapter
        assert (my_u != payload)
        self._checkpoint = SolverState(my_u, t, n)

    def retrieve_checkpoint(self) -> tuple[fem.Function, float, int]:
        """
        Resets the FEniCSx participant state to the state of the stored checkpoint.

        Returns
        -------
        u : FEniCSx Function
            Current state of the physical variable of interest for this participant.
        t : double
            Current simulation time.
        n : int
            Current time window (iteration) number.
        """
        assert (not self.is_time_window_complete())
        assert self._checkpoint is not None
        logger.debug("Restore solver state")
        return self._checkpoint.get_state()

    def advance(self, dt: float) -> float:
        """
        Advances coupling in preCICE.

        Parameters
        ----------
        dt : double
            Length of timestep used by the solver.

        Notes
        -----
        Refer advance() in https://github.com/precice/python-bindings/blob/develop/precice.pyx

        Returns
        -------
        max_dt : double
            Maximum length of timestep to be computed by solver.
        """
        self._first_advance_done = True
        max_dt: float = self._participant.advance(dt)
        return max_dt

    def finalize(self) -> None:
        """
        Finalizes the coupling via preCICE and the adapter. To be called at the end of the simulation.

        Notes
        -----
        Refer finalize() in https://github.com/precice/python-bindings/blob/develop/precice.pyx
        """
        self._participant.finalize()

    def get_participant_name(self) -> str:
        """
        Returns
        -------
        participant_name : string
            Name of the participant.
        """
        return self._config.get_participant_name()

    def is_coupling_ongoing(self) -> bool:
        """
        Checks if the coupled simulation is still ongoing.

        Notes
        -----
        Refer is_coupling_ongoing() in https://github.com/precice/python-bindings/blob/develop/precice.pyx

        Returns
        -------
        tag : bool
            True if coupling is still going on and False if coupling has finished.
        """
        return bool(self._participant.is_coupling_ongoing())

    def is_time_window_complete(self) -> bool:
        """
        Tag to check if implicit iteration has converged.

        Notes
        -----
        Refer is_time_window_complete() in https://github.com/precice/python-bindings/blob/develop/precice.pyx

        Returns
        -------
        tag : bool
            True if implicit coupling in the time window has converged and False if not converged yet.
        """
        return bool(self._participant.is_time_window_complete())

    def get_max_time_step_size(self) -> float:
        max_dt: float = self._participant.get_max_time_step_size()
        return max_dt

    def requires_writing_checkpoint(self) -> bool:
        return bool(self._participant.requires_writing_checkpoint())

    def requires_reading_checkpoint(self) -> bool:
        return bool(self._participant.requires_reading_checkpoint())

    def set_mesh_access_region(
        self,
        mesh_name: str,
        access_region: Sequence[Sequence[float]] | npt.NDArray[np.float64],
    ) -> None:
        """
        Defines the access region for the just-in-time mapping.

        Parameters
        ----------
            mesh_name: The name of the mesh for which the access region is defined
            access_region: A list of tuples defining the access region. Expects a list of 2 points.
        """
        self.start_profiling_section("fenicsxprecice.set_mesh_access_region")
        if len(access_region) != 2:  # should also be fine for 3d cases
            raise Exception(
                "Two points to define the access region were expected but {} were given.".format(
                    len(access_region)))
        if len(access_region[0]) != len(access_region[1]):
            raise Exception("The dimensions of the given points are not the same.")
        ar: list[float] = [0.0] * (len(access_region[0]) * 2)
        for idx, v in enumerate(access_region[0]):
            ar[idx * 2] = float(v)
        for idx, v in enumerate(access_region[1]):
            ar[1 + idx * 2] = float(v)

        self.stop_last_profiling_section()

        self._participant.set_mesh_access_region(mesh_name, ar)

    def start_profiling_section(self, event_name: str) -> None:
        """
        Starts a profiling section in preCICE with the given event name.

        Parameters
        ----------
            event_name: Name of the profiling section.
        """
        self._participant.start_profiling_section(event_name)

    def stop_last_profiling_section(self) -> None:
        """
        Stops the last profiling section started in preCICE.
        """
        self._participant.stop_last_profiling_section()
