import json
import logging
import os
import pathlib
import pdb
import shutil
import subprocess
import time
from typing import Optional

import numpy as np
import xarray

from pyurbanair.base_forward_model import BaseForwardModel
from pyurbanair.utils.digital_filter import (
    derive_seed,
    read_elapsed_time,
    reset_elapsed_time,
    write_elapsed_time,
)

from . import LOCAL_EXECUTE_SCRIPT, UDALES_PATH, _script_dir
from .utils.clean_up_utils import clean_output_dir, clean_temp_dir
from .utils.config_utils import create_config_sh
from .utils.dir_utils import get_project_root, get_udales_directory_paths
from .utils.discrepancy_utils import (
    extract_discrepancy_coefficients,
    validate_discrepancy_sgs_constant,
    validate_model_discrepancy,
    write_model_discrepancy,
)
from .utils.file_update_utils import set_facet_roughness, wall_function_fallback_share
from .utils.file_utils import copy_files
from .utils.inlet_turbulence_utils import (
    INLET_TURBULENCE_KEYS,
    apply_inlet_turbulence,
    is_inlet_turbulence_enabled,
    validate_inlet_turbulence,
)
from .utils.namoptions_utils import NamoptionsFile, rename_namoptions_file
from .utils.ncpu_utils import validate_and_sync_ncpu
from .utils.nudging_utils import apply_time_varying_inflow
from .utils.params_utils import get_param_value, is_time_varying_params, merge_params
from .utils.random_utils import apply_random_initial_condition
from .utils.run_monitor import InstabilityCheck, run_with_dt_watchdog
from .utils.save_frequency_utils import (
    apply_output_frequency,
    apply_save_only_last_timestep,
)
from .utils.solver_build import prepare_solver, solver_source_dir, validate_solver
from .utils.stl_utils import fit_stl_to_domain
from .utils.warm_start_utils import (
    clean_output_except_warmstart_files,
    clear_carry,
    fetch_carry,
    identify_generated_warmstart_file,
    remove_old_warmstart_files,
    set_trestart,
    set_warm_start,
    stage_discrepancy_warmstart,
    store_carry,
    update_warmstart_file_from_xarray,
)
from .utils.window_checkpoint import WindowCheckpoint, validate_carry

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Glob patterns for the grid-dependent IBM geometry files that the STL->IBM
# Fortran step produces and that a precomputed bundle reuses.
PRECOMPUTED_GEOM_PATTERNS = (
    "solid_*.txt",
    "fluid_boundary_*.txt",
    "facet_sections_*.txt",
)

# Compiled-in &NAMSUBGRID closure switches from u-dales/src/modsubgriddata.f90.
# Used when the key is absent from a case's namoptions, where the Fortran default
# — not False — is what the solver actually runs with.
UDALES_DEFAULT_LSMAGORINSKY = False
UDALES_DEFAULT_LVREMAN = True

# Modulus of the LCG in u-dales/src/modstartup.f90::randomnize, which advances
# &RUN irandom as `mod(ir*8121 + 28411, 134456)` in 32-bit integers.
IRANDOM_MODULUS = 134456

# SGS closure name -> the mutually exclusive &NAMSUBGRID switch set it implies.
# These are exactly the three closure switches uDALES declares in the NAMSUBGRID
# namelist (u-dales/src/modsubgrid.f90); writing any *undeclared* key makes the
# namelist read abort with `stop 1`, so this map must not grow invented keys.
# All three are always written so the result never depends on what the case
# template happened to contain.
CLOSURE_SWITCHES: dict[str, dict[str, bool]] = {
    "smagorinsky": {"lsmagorinsky": True, "lvreman": False, "loneeqn": False},
    "vreman": {"lsmagorinsky": False, "lvreman": True, "loneeqn": False},
    "oneeqn": {"lsmagorinsky": False, "lvreman": False, "loneeqn": True},
}

# ``oneeqn`` is a real uDALES closure but is not usable through this wrapper; the
# name is kept in CLOSURE_SWITCHES so the rejection can explain *why* rather than
# reading as a typo.
UNSUPPORTED_CLOSURES = {
    "oneeqn": (
        "the one-equation closure carries prognostic SGS TKE, initialised (and "
        "used for the inflow ghost cells) from the 'tke' column of prof.inp. The "
        "wrapper's preprocessing writes that column as zero "
        "(python_udgeom/preprocessing.py: obj.tke = 0), so uDALES clamps it to "
        "e12min=5e-5 and the run starts from a degenerate SGS field. Its "
        "constants (cm/ce1/ce2) are also not in the NAMSUBGRID namelist, so "
        "sgs_constant would have no target"
    ),
}


# Share of IBM wall sections within e*z0 of their facet above which
# `_apply_roughness` warns.
ROUGHNESS_FALLBACK_WARN_SHARE = 0.25


# Smallest z0 that survives the ``%10.6f`` write in ``set_facet_roughness``.
MIN_ROUGHNESS_LENGTH = 1e-6


def validate_roughness_length(z0: float, name: str = "roughness_length") -> float:
    """Return ``z0`` as a float, raising unless it is a finite length >= 1e-6 m.

    uDALES treats z0 = 0 as free slip (the wall function skips the facet). A
    smaller positive z0 would be written as 0.000000, and the facet type would
    then stay free slip for every later window of that member.
    """
    z0 = float(z0)
    if not np.isfinite(z0) or z0 < MIN_ROUGHNESS_LENGTH:
        raise ValueError(
            f"{name} must be a finite z0 >= {MIN_ROUGHNESS_LENGTH} m, got {z0}"
        )
    return z0


def split_roughness_params(
    params: Optional[xarray.Dataset],
) -> Optional[tuple[float, float]]:
    """``(roughness_length_wall, roughness_length_ground)`` from the params.

    None when neither is set. Raises when only one is set, or when either is
    set together with ``roughness_length``: the pair replaces it.
    """
    wall = get_param_value(params, "roughness_length_wall")
    ground = get_param_value(params, "roughness_length_ground")
    if wall is None and ground is None:
        return None
    if (
        wall is None
        or ground is None
        or get_param_value(params, "roughness_length") is not None
    ):
        raise ValueError(
            "Set either roughness_length or both roughness_length_wall and "
            "roughness_length_ground in the params, not a mix."
        )
    return wall, ground


def validate_closure(closure: Optional[str]) -> None:
    """Reject SGS closure names this wrapper cannot honour.

    ``None`` is always valid — it means "keep the case template's switches".
    """
    if closure is None:
        return
    if closure not in CLOSURE_SWITCHES:
        raise ValueError(
            f"closure must be one of {sorted(CLOSURE_SWITCHES)} or None "
            f"(keep the case template's switches), got '{closure}'"
        )
    if closure in UNSUPPORTED_CLOSURES:
        raise ValueError(
            f"closure='{closure}' is not supported by pyudales: "
            f"{UNSUPPORTED_CLOSURES[closure]}. Use 'smagorinsky' or 'vreman'."
        )


# Turbulent inlet. The schema and the generator live in
# ``utils.inlet_turbulence_utils`` (each backend's module owns its own schema, as
# in pylbm/pypalm); this module only re-exports the validator so callers and
# tests have one obvious entry point.
#
# Note which of uDALES' two inlet-turbulence routes this drives. The Lund (1998)
# recycling generator (``iinletgen``) remains unreachable dead code — it is in no
# namelist, ``call initinlet`` is commented out (``program.f90:77``), ``inletgen``
# (``modinlet.f90:204``) has no call site, and ``modboundary.f90`` never reads its
# output ``u0inletbc``. The wrapper drives the *precursor/driver* route instead
# (``BCxm=3`` -> ``idriver=2``), feeding it planes synthesised in Python. See
# ``docs/pyudales.md`` §6.1.
#
# ``validate_inlet_turbulence`` / ``INLET_TURBULENCE_KEYS`` are imported above
# and re-exported here for callers that already reach for them on this module.
__all__ = [
    "ForwardModel",
    "INLET_TURBULENCE_KEYS",
    "UdalesForwardModel",
    "save_precomputed_geometry",
    "validate_closure",
    "validate_inlet_turbulence",
]


def save_precomputed_geometry(
    experiment_dir: pathlib.Path,
    dest_dir: pathlib.Path,
    namoptions_path: Optional[pathlib.Path] = None,
) -> pathlib.Path:
    """Bundle IBM geometry files from a completed run for later reuse.

    Copies the ``solid_*``/``fluid_boundary_*``/``facet_sections_*`` files
    produced by a from-STL preprocessing run into ``dest_dir`` and writes a
    ``geom_meta.json`` recording the grid (itot/jtot/ktot) and nfcts. Point a
    later run's ``precomputed_geom_dir`` at ``dest_dir`` to skip the expensive
    STL->IBM Fortran step.

    Args:
        experiment_dir: Experiment dir of a from-STL run (``gen_geom=.true.``).
        dest_dir: Destination bundle directory (created if needed).
        namoptions_path: namoptions to read the grid from; defaults to the
            ``namoptions.*`` inside ``experiment_dir``.

    Returns:
        The destination directory.
    """
    experiment_dir = pathlib.Path(experiment_dir)
    dest_dir = pathlib.Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    copied: list[str] = []
    for pattern in PRECOMPUTED_GEOM_PATTERNS:
        for src in sorted(experiment_dir.glob(pattern)):
            shutil.copy2(src, dest_dir / src.name)
            copied.append(src.name)
    if not copied:
        raise FileNotFoundError(
            "No IBM geometry files (solid_*/fluid_boundary_*/facet_sections_*) "
            f"found in {experiment_dir}; run preprocessing from the STL first."
        )

    if namoptions_path is None:
        matches = sorted(experiment_dir.glob("namoptions.*"))
        if not matches:
            raise FileNotFoundError(f"No namoptions.* found in {experiment_dir}")
        namoptions_path = matches[0]
    namoptions = NamoptionsFile(pathlib.Path(namoptions_path))
    meta = {
        "grid": {
            k: namoptions.get_value_as_int("DOMAIN", k)
            for k in ("itot", "jtot", "ktot")
        },
        "nfcts": namoptions.get_value_as_int("WALLS", "nfcts"),
        "files": sorted(copied),
    }
    with open(dest_dir / "geom_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    logger.info(
        "Saved precomputed geometry bundle (%d files) to %s", len(copied), dest_dir
    )
    return dest_dir


DEFAULT_TEMP_DIR = lambda cwd: pathlib.Path(f"{cwd}/.temp")

# Default parameter values as xarray.Dataset
DEFAULT_PARAMS = xarray.Dataset(
    data_vars={
        "inflow_angle": 0,
        "velocity_magnitude": 3,
        "pressure_gradient_magnitude": 0.0041912,
    },
)

DEFAULT_NUDGING_CONFIG = {
    "tnudge": 10.0,
    "nnudge": 0,
}

DomainBounds = tuple[
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
]


def _augment_runtime_library_paths(env: dict[str, str]) -> None:
    """Ensure runtime loader can find shared libraries in active pixi/conda env."""
    lib_paths: list[pathlib.Path] = []

    conda_prefix = env.get("CONDA_PREFIX")
    pixi_environment = env.get("PIXI_ENVIRONMENT")

    prefix_candidates: list[pathlib.Path] = []
    if conda_prefix:
        prefix_candidates.append(pathlib.Path(conda_prefix))
    if pixi_environment:
        pixi_path = pathlib.Path(pixi_environment)
        if pixi_path.exists():
            prefix_candidates.append(pixi_path)
        else:
            prefix_candidates.append(
                get_project_root() / ".pixi" / "envs" / pixi_environment
            )

    for prefix_path in prefix_candidates:
        if not prefix_path.exists():
            continue
        lib_dir = prefix_path / "lib"
        if lib_dir.exists():
            lib_paths.append(lib_dir)

        # Also include optional NVHPC-local netcdf-fortran install used by CUDA/LBM.
        local_netcdf_lib = prefix_path / ".nvhpc" / "netcdf-fortran" / "lib"
        if local_netcdf_lib.exists():
            lib_paths.append(local_netcdf_lib)

    if not lib_paths:
        return

    existing = env.get("LD_LIBRARY_PATH", "")
    prefix = ":".join(str(p) for p in lib_paths)
    env["LD_LIBRARY_PATH"] = f"{prefix}:{existing}" if existing else prefix


class ForwardModel(BaseForwardModel):
    """
    Forward model class.

    The forward model is a wrapper around the uDALES code.
    """

    def __init__(
        self,
        case_dir: pathlib.Path,
        experiment_name: str = "300",
        ncpu: int = 4,
        simulation_time: float | None = None,
        nx: int | None = None,
        ny: int | None = None,
        nz: int | None = None,
        bounds: DomainBounds | None = None,
        matlab_bin: Optional[pathlib.Path] = None,
        save_only_last_timestep: bool = False,
        lazy_output: bool = False,
        output_frequency: Optional[float] = None,
        params: Optional[xarray.Dataset] = None,
        results_dir: Optional[pathlib.Path] = None,
        verbose: bool = True,
        temp_dir: Optional[pathlib.Path] = None,
        experiment_base_dir: Optional[pathlib.Path] = None,
        output_dir: Optional[pathlib.Path] = None,
        boundary_condition: str = "periodic",
        closure: Optional[str] = None,
        sgs_constant: Optional[float] = None,
        roughness_length: Optional[float] = None,
        spinup_time: float = 0.0,
        nudging_config: Optional[dict] = None,
        precomputed_geom_dir: Optional[str] = None,
        instability_check: Optional[dict] = None,
        inlet_turbulence: Optional[dict] = None,
        model_discrepancy: Optional[dict] = None,
        per_member_irandom: bool = False,
        outflow_buffer: Optional[float] = None,
    ) -> None:
        """
        Initialize the ForwardModel.

        Args:
            case_dir: The directory containing the original case files.
            experiment_name: The name of the experiment.
            ncpu: The number of CPUs to use.
            simulation_time: Total simulation runtime in seconds. If provided,
                writes &RUN runtime in namoptions.
            nx: Number of grid cells in x direction (maps to itot in namoptions).
            ny: Number of grid cells in y direction (maps to jtot in namoptions).
            nz: Number of grid cells in z direction (maps to ktot in namoptions).
            bounds: Domain bounds in the form
                ((xmin, xmax), (ymin, ymax), (zmin, zmax)).
                Domain lengths are written to xlen/ylen/zsize in namoptions.
            matlab_bin: The path to the MATLAB binary; only MATLAB preprocessing needs it.
            save_only_last_timestep: If True, only the last timestep will be saved. Overwrites save_frequency.
            lazy_output: If True, a cold-start ``run_single`` returns the state
                backed by dask (one frame per block), still reading the
                fielddumps, instead of loading it: a caller that writes it out
                block by block before ``_clean_output`` never holds the whole
                run in memory (scripts/surrogate/generate_data.py). Warm starts
                and ``__call__`` load it as usual.
            output_frequency: The frequency at which the output will be saved.
            params: The parameters of the forward model.
                Currently, we only support the following parameters:
                - inflow_angle: The angle of the inflow wind speed in degrees (measured from positive x-axis).
                - velocity_magnitude: The magnitude of the inflow wind speed (m/s).
                - pressure_gradient_magnitude: The magnitude of the inflow pressure gradient (Pa/m).
            closure: SGS closure to force in ``&NAMSUBGRID`` — ``"smagorinsky"``
                (constant ``cs``) or ``"vreman"`` (constant ``c_vreman``). The
                chosen switch is set ``.true.`` and the other two ``.false.``, so
                the closure no longer depends on the case template.
                ``sgs_constant`` follows automatically (see
                :meth:`_apply_sgs_setting`). ``"oneeqn"`` is recognised but
                rejected — see :data:`UNSUPPORTED_CLOSURES`. Default ``None``
                leaves the template's switches untouched.
            roughness_length: Momentum roughness length z0 (m) of every facet
                type in use, written to ``factypes.inp`` before each run (see
                :meth:`_apply_roughness`). A ``roughness_length`` in the params
                Dataset overrides it. None leaves the preprocessed value.
            results_dir: The directory where the results will be saved.
            verbose: If True, print output from Fortran code execution. If False, suppress all output.
            temp_dir: The base temp directory (defaults to {cwd}/.temp).
            experiment_base_dir: The base directory for experiments (defaults to {temp_dir}/experiment).
            output_dir: The directory for intermediate uDALES outputs (defaults to {temp_dir}/outputs).
            nudging_config: Optional dict with nudging tunables for time-varying params.
                Supported keys: ``tnudge`` (relaxation timescale in seconds, default 10.0),
                ``nnudge`` (number of levels from bottom NOT nudged, default 0), and
                ``nnudge_meters`` (height in meters below which nudging is NOT applied;
                converted to a level count and takes precedence over ``nnudge``).
            precomputed_geom_dir: Optional path to a directory of precomputed IBM
                geometry files (``solid_*``/``fluid_boundary_*``/``facet_sections_*``,
                as written by a prior from-STL preprocessing run, e.g. via
                :func:`save_precomputed_geometry`). When set, preprocessing copies
                these files instead of re-running the expensive STL->IBM Fortran
                classifier. Relative paths resolve against the project root. Leave
                as ``None`` (default) to generate the geometry from the STL.
                The files are grid-specific; if the directory contains a
                ``geom_meta.json`` its recorded grid is checked against the active
                domain and a mismatch raises.
            instability_check: Optional dict configuring the dt-collapse
                watchdog (see :class:`.utils.run_monitor.InstabilityCheck`).
                Supported keys: ``enabled`` (default True), ``min_dt``
                (absolute timestep floor, default 1e-6), ``patience`` (consecutive
                sub-floor steps before killing, default 40), ``warmup_steps``
                (default 20), ``poll_interval_s`` (default 2.0). When the
                timestep collapses the run is killed early and reported as a
                failure, so the ensemble resamples it from a successful donor.
            model_discrepancy: Opt-in native Vreman strain/rotation correction.
                Requires explicit height band, gradient regularization and cap.
                Static sgs_bias_b0/b1/b2 Dataset fields default to zero.
            inlet_turbulence: Optional dict enabling the turbulent inlet,
                sharing the ``{"enabled": bool, ...}`` schema used by the other
                backends. ``None``/``{}``/``{"enabled": False}`` (the default) is
                a strict no-op — nothing is written to namoptions and no driver
                files appear. ``{"enabled": True}`` switches the inlet to
                uDALES' precursor/driver route (``BCxm=3``) fed by driver planes
                synthesised in Python from the same inflow parameters, and turns
                volume nudging off. Requires
                ``boundary_condition='inflow_outflow'``. Tunables:
                ``intensity``, ``length_scale_x/y/z``, ``time_step``,
                ``driverjobnr``, ``seed``, ``lchunkread``, ``chunkread_size`` —
                see :mod:`.utils.inlet_turbulence_utils`.
            per_member_irandom: If True, write a per-member ``&RUN irandom``
                (the seed of uDALES' initial-velocity perturbation, otherwise
                hard-coded to 43 for every run) derived from the experiment
                name, so a cold-started ensemble gets realisation spread at
                fixed parameters. Only cold starts randomize; warm starts
                inherit the copied state. Default False writes nothing.
            outflow_buffer: ``inflow_outflow`` only: metres of flat ground added
                downstream of ``bounds`` (rounded up to whole cells; ``ncpu``
                must divide the extended ``nx``), as pypalm's ``outflow_buffer``
                does, so the convective outflow sits outside the bounds. The
                buildings beyond ``bounds`` are removed from the STL and the
                returned state is cropped back to ``bounds``. None (default)
                runs on ``bounds`` as given.
        """
        self.model_discrepancy = validate_model_discrepancy(model_discrepancy)
        self._discrepancy_defaults = extract_discrepancy_coefficients(
            params if self.model_discrepancy["enabled"] else None
        )
        self._discrepancy_metadata: dict | None = None
        self._prepared_variant: bool | None = None
        self._prepared_tools = False
        super().__init__(results_dir=results_dir)

        # Verbose flag for controlling output
        self.verbose = verbose
        self.stdout = None if self.verbose else subprocess.DEVNULL
        self.stderr = None if self.verbose else subprocess.DEVNULL

        self.clean_output = True

        # Create directory paths dataclass with defaults or provided paths
        self.dirs = get_udales_directory_paths(
            case_dir=case_dir,
            experiment_name=experiment_name,
            udales_root_path=UDALES_PATH,
            temp_dir=temp_dir,
            experiment_base_dir=experiment_base_dir,
            output_dir=output_dir,
            results_dir=results_dir,
        )

        self._warmstart_template_dir = self.dirs.experiment_dir / "warmstart_template"
        self.warmstart_template_file: pathlib.Path | None = None

        # Save only the last timestep
        self.save_only_last_timestep = save_only_last_timestep
        self.lazy_output = lazy_output

        # Save frequency
        if save_only_last_timestep:
            self.output_frequency = None
        else:
            self.output_frequency = output_frequency

        # MATLAB binary
        self.matlab_bin = matlab_bin

        # Initialize params by merging provided params with defaults
        self.params = merge_params(
            existing_params=DEFAULT_PARAMS,
            new_params=params,
        )
        if self.params is None:
            raise ValueError("ForwardModel requires at least one inflow parameter.")

        # Copy files from case_dir to experiment_dir
        copy_files(self.dirs.case_dir, self.dirs.experiment_dir)

        # Rename the namoptions file to have the experiment_name as its extension
        rename_namoptions_file(self.dirs.experiment_dir, self.dirs.experiment_name)

        self.bounds: DomainBounds | None = None

        self.spinup_time = spinup_time
        self._simulation_time = simulation_time

        # Apply boundary conditions (x-direction configurable, y always periodic)
        if boundary_condition not in ("periodic", "inflow_outflow"):
            raise ValueError(
                f"boundary_condition must be 'periodic' or 'inflow_outflow', "
                f"got '{boundary_condition}'"
            )
        self.boundary_condition = boundary_condition

        # Outflow buffer: the grid is extended downstream and the output cropped
        # back to `bounds` (`_output_nx`); None leaves the grid as given.
        self._output_nx: Optional[int] = None
        self._output_x_length: Optional[float] = None
        nx, bounds = self._extend_for_outflow_buffer(outflow_buffer, nx, bounds)

        self._apply_runtime_override(simulation_time=simulation_time)
        self._apply_domain_overrides(nx=nx, ny=ny, nz=nz, bounds=bounds)
        self._apply_boundary_condition()

        # Turbulent inlet. Validation only at construction; the planes and the
        # &DRIVER keys are written per call in `_apply_inflow_settings`, because
        # they depend on the run-time parameters and on how far this member has
        # already been advanced. The disabled path writes nothing at all, so a
        # default run stays byte-identical.
        validate_inlet_turbulence(
            inlet_turbulence, boundary_condition, self.dirs.experiment_name
        )
        self.inlet_turbulence = dict(inlet_turbulence or {})
        self.per_member_irandom = per_member_irandom

        # Seconds of synthetic turbulence history this member has consumed,
        # used to pick the slice each window gets (see
        # pyurbanair.utils.digital_filter.read_elapsed_time, which documents why
        # this is not exactly physical time under ESMDA). It cannot be read back
        # from `state`:
        # `_prepare_warmstart` writes timee=0 into every restart, so the solver
        # clock — and the state's own time coordinate — restart each window.
        #
        # The authoritative copy lives on disk (`read_elapsed_time`), because
        # parallel ensembles run each member in a forkserver worker that
        # discards attribute mutations; this is a cache of it, refreshed at the
        # top of every `run_single`.
        #
        # A freshly constructed model always starts at 0: the file exists to
        # cross the worker-process boundary *within* a run, not to resume a
        # previous one. Reusing `paths.experiment_dir` must not silently change
        # the inlet realisation for an identical config and seed.
        reset_elapsed_time(self.dirs)
        self._elapsed_time = 0.0

        # SGS closure. ``None`` keeps whatever the case template sets, so runs
        # that don't ask for a closure stay byte-identical.
        validate_closure(closure)
        self.closure = closure
        self._apply_closure()
        # Validate the effective template closure before preparation or launch.
        self._apply_discrepancy_settings(params)

        # Per-backend default for the SGS constant, overridden by a `sgs_constant`
        # in the params Dataset when one is supplied. None leaves the case
        # template's value alone. Applied in `_apply_sgs_setting`, not here, so it
        # follows the same per-call path as an estimated value.
        self.sgs_constant = float(sgs_constant) if sgs_constant is not None else None
        # Per-backend default z0, overridden by a `roughness_length` in params;
        # applied per call in `_apply_roughness`, like the SGS constant.
        self.roughness_length = (
            validate_roughness_length(roughness_length)
            if roughness_length is not None
            else None
        )

        # Optionally reuse precomputed IBM geometry instead of re-running the
        # (expensive) STL->IBM preprocessing. Runs after the domain overrides so
        # the grid-consistency check sees the final itot/jtot/ktot.
        self.precomputed_geom_dir = precomputed_geom_dir
        if precomputed_geom_dir is not None:
            self._configure_precomputed_geometry(precomputed_geom_dir)

        # Validate and sync NCPU with nprocx * nprocy from namoptions
        self.ncpu = validate_and_sync_ncpu(
            dirs=self.dirs,
            ncpu=ncpu,
        )

        # Create a config.sh file where the environment variables are set
        create_config_sh(
            dirs=self.dirs,
            matlab_bin=self.matlab_bin,
            ncpu=self.ncpu,
        )

        # Store nudging config for time-varying params.
        # When using inflow_outflow BCs, nudging is required for stability,
        # so provide sensible defaults if no nudging config was given.
        self._nudging_config = nudging_config or {}
        if not self._nudging_config and self.boundary_condition == "inflow_outflow":
            self._nudging_config = DEFAULT_NUDGING_CONFIG

        # Watchdog that kills the run early if the timestep collapses (numerical
        # instability), so the ensemble can resample it without waiting for the
        # slow eventual crash.
        self._instability_check = InstabilityCheck.from_config(instability_check)

        # NOTE: inflow settings (nudging files, prof.inp, lscale.inp updates)
        # are NOT applied here.  They are deferred to run_single() via
        # _apply_inflow_settings() so that they run AFTER preprocessing
        # (which deletes generated files via clean_temp_dir) and with the
        # final parameter values (which may be provided at call time).

        if self.save_only_last_timestep:
            apply_save_only_last_timestep(self.dirs)
        elif self.output_frequency is not None:
            apply_output_frequency(self.dirs, self.output_frequency)

        logger.info(f"Experiment name: {self.dirs.experiment_name}")
        logger.info(f"Case dir: {self.dirs.case_dir}")
        logger.info(f"Temp dir: {self.dirs.temp_dir}")
        logger.info(f"Experiment base dir: {self.dirs.experiment_base_dir}")
        logger.info(f"Experiment dir: {self.dirs.experiment_dir}")
        logger.info(f"Output dir: {self.dirs.output_dir}")
        logger.info(f"NCPU: {self.ncpu}")
        logger.info(f"MATLAB bin: {self.matlab_bin}")

    def _apply_runtime_override(self, simulation_time: float | None) -> None:
        """Apply optional simulation runtime override to namoptions.

        When spinup_time > 0 the effective runtime written to namoptions is
        ``simulation_time + spinup_time``; the extra output produced during
        the spinup window is trimmed in ``run_single``.
        """
        if simulation_time is None:
            return
        if simulation_time <= 0:
            raise ValueError("simulation_time must be > 0.")

        effective_time = simulation_time + self.spinup_time

        namoptions_path = (
            self.dirs.experiment_dir / f"namoptions.{self.dirs.experiment_name}"
        )
        namoptions = NamoptionsFile(namoptions_path)
        namoptions.set_value("RUN", "runtime", effective_time)
        namoptions.write()

    def _apply_domain_overrides(
        self,
        nx: int | None,
        ny: int | None,
        nz: int | None,
        bounds: DomainBounds | None,
    ) -> None:
        """Apply optional domain overrides to namoptions."""
        provided_any = any(v is not None for v in (nx, ny, nz, bounds))
        if not provided_any:
            return

        if nx is None or ny is None or nz is None or bounds is None:
            raise ValueError(
                "If one of nx/ny/nz/bounds is provided, all four must be provided."
            )

        if nx <= 0 or ny <= 0 or nz <= 0:
            raise ValueError("nx, ny, and nz must all be positive integers.")

        for axis_name, axis_bounds in zip(("x", "y", "z"), bounds):
            if axis_bounds[1] <= axis_bounds[0]:
                raise ValueError(
                    f"Invalid {axis_name} bounds: upper bound must be greater than lower bound."
                )

        namoptions_path = (
            self.dirs.experiment_dir / f"namoptions.{self.dirs.experiment_name}"
        )
        namoptions = NamoptionsFile(namoptions_path)
        namoptions.set_value("DOMAIN", "itot", nx)
        namoptions.set_value("DOMAIN", "jtot", ny)
        namoptions.set_value("DOMAIN", "ktot", nz)
        namoptions.set_value("DOMAIN", "xlen", bounds[0][1] - bounds[0][0])
        namoptions.set_value("DOMAIN", "ylen", bounds[1][1] - bounds[1][0])
        namoptions.set_value("INPS", "zsize", bounds[2][1] - bounds[2][0])
        namoptions.write()

        self.bounds = bounds
        self._fit_stl_geometry(namoptions_path, bounds)

    def _extend_for_outflow_buffer(
        self,
        buffer: Optional[float],
        nx: int | None,
        bounds: DomainBounds | None,
    ) -> tuple[int | None, DomainBounds | None]:
        """Extend ``nx``/``bounds`` downstream by ``buffer`` m (whole cells).

        The same rounding as pypalm's ``outflow_buffer``, so both backends run
        on the same extended grid. ``_load_and_postprocess_state`` crops the
        output back to the original ``nx``.
        """
        if buffer is None:
            return nx, bounds
        buffer = float(buffer)
        if self.boundary_condition != "inflow_outflow":
            raise ValueError("outflow_buffer needs boundary_condition='inflow_outflow'")
        if buffer <= 0.0:
            raise ValueError(f"outflow_buffer must be > 0 m, got {buffer}")
        if not nx or bounds is None:
            raise ValueError("outflow_buffer needs nx and bounds")
        (xmin, xmax), y_bounds, z_bounds = bounds
        dx = (xmax - xmin) / nx
        cells = int(np.ceil(buffer / dx - 1e-9))
        self._output_nx = int(nx)
        self._output_x_length = float(xmax - xmin)
        return int(nx) + cells, ((xmin, xmax + cells * dx), y_bounds, z_bounds)

    def _fit_stl_geometry(
        self, namoptions_path: pathlib.Path, bounds: DomainBounds
    ) -> None:
        """Move the STL into uDALES' frame and give the whole floor ground facets.

        uDALES always starts its grid at 0, so a vertex at x=0 moves to
        x=-xmin (e.g. +100 when xmin=-100). Then ``fit_stl_to_domain`` adds
        ground where the STL's does not reach (the upstream fetch, an outflow
        buffer) and drops the buildings in the buffer. The file is rewritten
        only when one of the two changes it.
        """
        import trimesh

        namoptions = NamoptionsFile(namoptions_path)
        stl_filename = namoptions.get_value("INPS", "stl_file")
        if stl_filename is None:
            logger.warning("No stl_file found in namoptions; skipping STL fit.")
            return

        stl_path = self.dirs.experiment_dir / stl_filename.strip().strip("'\"")
        if not stl_path.exists():
            logger.warning("STL file %s not found; skipping STL fit.", stl_path)
            return

        mesh = trimesh.load(stl_path)
        offsets = np.array([-axis[0] for axis in bounds], dtype=float)
        shifted = bool(np.any(offsets != 0.0))
        if shifted:
            mesh.vertices += offsets
            logger.info(
                "Shifted STL vertices by (%.2f, %.2f, %.2f) for negative-bound domain.",
                *offsets,
            )
        fitted = fit_stl_to_domain(
            mesh,
            x_length=bounds[0][1] - bounds[0][0],
            y_length=bounds[1][1] - bounds[1][0],
            x_keep=self._output_x_length,
        )
        if fitted is not None:
            mesh = fitted
        if shifted or fitted is not None:
            mesh.export(stl_path)

    def _crop_outflow_buffer(self, state: xarray.Dataset) -> xarray.Dataset:
        """Drop the outflow buffer columns, so the state covers ``bounds``."""
        if self._output_nx is None:
            return state
        keep = slice(0, self._output_nx)
        return state.isel({d: keep for d in ("xt", "xm") if d in state.dims})

    def _pad_outflow_buffer(self, state: xarray.Dataset) -> xarray.Dataset:
        """Fill the buffer of a cropped state by repeating its last column.

        A warm start needs the full extended grid; the buffer is flat ground, so
        the outflow column is the natural guess (pypalm does the same).
        """
        if self._output_nx is None or self._output_x_length is None:
            return state
        assert self.bounds is not None  # set with the buffer
        dx = self._output_x_length / self._output_nx
        itot = int(round((self.bounds[0][1] - self.bounds[0][0]) / dx))
        for dim in ("xt", "xm"):
            if dim not in state.dims or state.sizes[dim] >= itot:
                continue
            extra = itot - state.sizes[dim]
            coords = state[dim].values[-1] + dx * np.arange(1, extra + 1)
            tail = state.isel({dim: [-1] * extra}).assign_coords({dim: coords})
            state = xarray.concat([state, tail], dim=dim, data_vars="minimal")
        return state

    def _apply_boundary_condition(self) -> None:
        """Apply x-direction boundary condition to namoptions (y is always periodic)."""
        namoptions_path = (
            self.dirs.experiment_dir / f"namoptions.{self.dirs.experiment_name}"
        )
        namoptions = NamoptionsFile(namoptions_path)
        bcxm = 1 if self.boundary_condition == "periodic" else 2
        namoptions.set_value("BC", "BCxm", bcxm)
        namoptions.set_value("BC", "BCym", 1)
        if self.boundary_condition == "inflow_outflow":
            namoptions.set_value("BC", "BCtopm", 3)
        namoptions.write()

    def _apply_closure(self) -> None:
        """Force the SGS closure by writing the &NAMSUBGRID switches exclusively.

        No-op when ``closure`` is None — the case template's own switches stand,
        keeping default runs byte-identical. Otherwise all three closure switches
        are written (chosen one ``.true.``, the rest ``.false.``) so the active
        closure is fully determined by the config and not by whatever the
        template shipped. ``_apply_sgs_setting`` then reads these back and routes
        ``sgs_constant`` to the matching constant (``cs`` / ``c_vreman``).
        """
        if self.closure is None:
            return
        namoptions_path = (
            self.dirs.experiment_dir / f"namoptions.{self.dirs.experiment_name}"
        )
        namoptions = NamoptionsFile(namoptions_path)
        switches = CLOSURE_SWITCHES[self.closure]
        for key, enabled in switches.items():
            namoptions.set_value("NAMSUBGRID", key, ".true." if enabled else ".false.")
        namoptions.write()
        logger.info(
            "Set uDALES SGS closure to '%s' (&NAMSUBGRID %s)",
            self.closure,
            ", ".join(
                f"{k}={'.true.' if v else '.false.'}" for k, v in switches.items()
            ),
        )

    def set_results_dir(self, results_dir: pathlib.Path | None) -> None:
        """Change results directory, updating both base and dirs dataclass."""
        super().set_results_dir(results_dir)
        self.dirs.results_dir = results_dir

    def _window_runtime(self, warm_start: bool) -> float:
        """Seconds of physical time this call will simulate.

        A warm window drops the spinup (``run_single`` zeroes ``spinup_time``
        after the inflow settings are written, so the value cannot be read off
        ``self`` at that point).
        """
        simulation_time = self._simulation_time or 0.0
        return simulation_time if warm_start else simulation_time + self.spinup_time

    def _apply_inflow_settings(
        self, params: Optional[xarray.Dataset], warm_start: bool = False
    ) -> None:
        """Apply the inflow settings to the forward model."""
        if params is not None:
            self.params = merge_params(self.params, params)

        if self.params is None:
            raise ValueError("ForwardModel parameters are unexpectedly unset.")

        # Model-error knobs apply identically to both inflow branches, so resolve
        # them here, outside the branch (docs/archive/esmda_model_error_parameters.md §6.2).
        # When ``vertical_inflow_exponent`` (α) is estimated it overrides the
        # construction-time shear; ``sgs_constant`` is written to the &NAMSUBGRID
        # key of whichever closure is active (``cs`` or ``c_vreman``).
        # Each is a no-op when its parameter is absent, keeping default runs
        # byte-identical.
        nudging_config = self._resolve_nudging_config(self.params)
        self._apply_sgs_setting(self.params)
        self._apply_roughness(self.params)

        if is_inlet_turbulence_enabled(self.inlet_turbulence):
            # Synthetic driver planes replace BOTH the nudged inlet face and the
            # interior relaxation: under BCxm=3 the west face reads the planes,
            # not uprof, and nudging toward a smooth mean would damp the injected
            # fluctuations (see utils.inlet_turbulence_utils).
            spinup_time = 0.0 if warm_start else self.spinup_time
            logger.info(
                "Applying inflow via synthetic driver planes "
                "(warm_start=%s, elapsed=%.1f s, time_varying=%s)",
                warm_start,
                self._elapsed_time,
                is_time_varying_params(self.params),
            )
            apply_inlet_turbulence(
                params=self.params,
                dirs=self.dirs,
                config=self.inlet_turbulence,
                profile_config=nudging_config.get("profile_config"),
                spinup_time=spinup_time,
                simulation_time=(
                    self._simulation_time if self._simulation_time is not None else 0.0
                ),
                window_start_time=self._elapsed_time,
            )
        else:
            logger.info(
                "Applying inflow via nudging (time_varying=%s, BC=%s, nudging_config=%s)",
                is_time_varying_params(self.params),
                self.boundary_condition,
                nudging_config,
            )

            apply_time_varying_inflow(
                params=self.params,
                dirs=self.dirs,
                spinup_time=self.spinup_time,
                simulation_time=(
                    self._simulation_time if self._simulation_time is not None else 0.0
                ),
                boundary_condition=self.boundary_condition,
                **nudging_config,
            )

        if self.per_member_irandom:
            # uDALES seeds its initial-velocity perturbation with irandom=43 in
            # every run. randomnize() advances it with a 32-bit LCG modulo
            # IRANDOM_MODULUS, so a seed outside [0, IRANDOM_MODULUS) overflows
            # the first step and biases the perturbation.
            irandom = derive_seed(self.dirs.experiment_name) % IRANDOM_MODULUS
            apply_random_initial_condition(self.dirs, {"irandom": irandom})

    def _resolve_nudging_config(self, params: xarray.Dataset) -> dict:
        """Return a nudging-config copy with α overridden from ``params``.

        ``vertical_inflow_exponent`` overrides the power-law ``alpha`` inside the
        nudging config's ``profile_config`` so the inlet shear is per-member and
        ESMDA-estimable (docs/archive/esmda_model_error_parameters.md §2.1). Falls back to
        the construction-time config when the parameter is absent.
        """
        alpha = get_param_value(params, "vertical_inflow_exponent")
        if alpha is None:
            return self._nudging_config
        nudging_config = dict(self._nudging_config)
        profile_config = dict(nudging_config.get("profile_config") or {})
        profile_config.setdefault("type", "power_law")
        profile_config["alpha"] = float(alpha)
        nudging_config["profile_config"] = profile_config
        return nudging_config

    def _apply_sgs_setting(self, params: xarray.Dataset) -> None:
        """Write the per-member sub-grid-scale constant to the *active* closure's key.

        uDALES exposes one constant per SGS closure and reads only the one
        belonging to the closure that is switched on (``u-dales/src/modsubgrid.f90``,
        subroutine ``closure``):

        - Smagorinsky (``lsmagorinsky=.true.``) -> ``&NAMSUBGRID cs``, which seeds
          ``csz`` and hence the mixing length.
        - Vreman (``lvreman=.true.``) -> ``&NAMSUBGRID c_vreman``, the prefactor in
          ``ekm = c_vreman*sqrt(max(bb/aa, 0.))``.

        Writing ``cs`` under Vreman is completely inert, so the target key is
        chosen from the member's own switches. Absent switches fall back to the
        Fortran defaults in ``modsubgriddata.f90`` (``lsmagorinsky=.false.``,
        ``lvreman=.true.``) — an absent key means the compiled-in default applies,
        not False.

        No-op when ``sgs_constant`` is absent, preserving the template value
        (docs/archive/esmda_model_error_parameters.md §2.2).
        """
        # Precedence: an estimated/sampled `sgs_constant` in ``params`` wins; the
        # model config's ``sgs_constant`` is the per-backend fallback; absent in
        # both leaves the case template's value untouched.
        sgs = get_param_value(params, "sgs_constant")
        source = "params"
        if sgs is None:
            sgs = self.sgs_constant
            source = "model config"
        if sgs is None:
            return
        namoptions_path = (
            self.dirs.experiment_dir / f"namoptions.{self.dirs.experiment_name}"
        )
        namoptions = NamoptionsFile(namoptions_path)

        lsmagorinsky = namoptions.get_value_as_bool("NAMSUBGRID", "lsmagorinsky")
        if lsmagorinsky is None:
            lsmagorinsky = UDALES_DEFAULT_LSMAGORINSKY
        lvreman = namoptions.get_value_as_bool("NAMSUBGRID", "lvreman")
        if lvreman is None:
            lvreman = UDALES_DEFAULT_LVREMAN

        # ``closure`` branches ``if(lsmagorinsky) ... elseif(lvreman) ...
        # elseif(loneeqn)``, so Smagorinsky wins if both switches are true.
        if lsmagorinsky:
            key, closure_name = "cs", "Smagorinsky"
        elif lvreman:
            key, closure_name = "c_vreman", "Vreman"
        else:
            logger.warning(
                "sgs_constant=%.4f ignored: neither lsmagorinsky nor lvreman is "
                "active in %s, so no eddy-viscosity constant is read by uDALES.",
                float(sgs),
                namoptions_path,
            )
            return

        if getattr(self, "model_discrepancy", {}).get("enabled", False):
            validate_discrepancy_sgs_constant(namoptions, value=sgs)
        namoptions.set_value("NAMSUBGRID", key, f"{float(sgs):.4f}")
        namoptions.write()
        logger.info(
            "Set uDALES %s constant &NAMSUBGRID %s = %.4f (sgs_constant from %s)",
            closure_name,
            key,
            float(sgs),
            source,
        )

    def _apply_roughness(self, params: xarray.Dataset) -> None:
        """Write the momentum roughness length z0 into this member's factypes.inp.

        uDALES reads ``factypes.inp`` at every launch, so z0 can change per
        member and window without redoing the IBM preprocessing. Precedence as
        for ``sgs_constant``: params, then the model config; absent in both, or
        equal to the file's value (the default 0.05), nothing is written.
        ``roughness_length_wall`` and ``roughness_length_ground`` in the params
        (both, instead of ``roughness_length``) give the walls and the
        horizontal facets (ground and roofs) their own z0.

        The wall function evaluates the log law at each section's true wall
        distance d; sections with d <= e*z0 fall back to a reconstruction point
        further out and are skipped (no wall stress) if that is still too close
        (docs/pyudales.md "Roughness"). A warning flags z0 values for which
        over a quarter of the sections are that close (the larger z0 of a split).
        """
        z0_wall = None
        split = split_roughness_params(params)
        if split is not None:
            z0_wall = validate_roughness_length(split[0], "roughness_length_wall")
            z0 = validate_roughness_length(split[1], "roughness_length_ground")
            source = "params (wall, ground)"
        else:
            value = get_param_value(params, "roughness_length")
            source = "params"
            if value is None:
                value = self.roughness_length
                source = "model config"
            if value is None:
                return
            z0 = validate_roughness_length(value)
        expnr = self.dirs.experiment_name
        if not set_facet_roughness(self.dirs.experiment_dir, expnr, z0, z0_wall):
            return
        z0_max = max(z0, z0_wall or 0.0)
        share = wall_function_fallback_share(self.dirs.experiment_dir, z0_max)
        if share > ROUGHNESS_FALLBACK_WARN_SHARE:
            logger.warning(
                "%s=%.4g m: %.0f%% of the IBM wall sections lie "
                "within e*z0 = %.3f m of their facet, where uDALES reconstructs "
                "the velocity further out or drops the wall stress.",
                "roughness_length" if z0_wall is None else "max(z0_wall, z0_ground)",
                z0_max,
                100.0 * share,
                np.e * z0_max,
            )
        logger.info(
            "Set uDALES facet roughness z0 = %.6f m%s (from %s)",
            z0,
            "" if z0_wall is None else f", walls {z0_wall:.6f} m",
            source,
        )

    def save_results(self, state: xarray.Dataset, sim_name: str = "state") -> None:
        """Save simulation results to disk."""
        self._save_results(state, sim_name)

    def _clean_output(self) -> None:
        """Clean the output directory."""
        clean_output_dir(self.dirs)

    def _configure_precomputed_geometry(self, precomputed_geom_dir: str) -> None:
        """Point preprocessing at precomputed IBM geometry instead of the STL.

        The expensive part of uDALES preprocessing is the STL->IBM step
        (solid/fluid point classification + facet-to-cell matching), run by the
        Fortran ``IBM_preproc.exe``. For a fixed STL *and* grid it always
        produces the same ``solid_*``/``fluid_boundary_*``/``facet_sections_*``
        files, so they can be computed once and reused.

        This flips ``gen_geom`` to ``.false.`` and sets ``geom_path`` in
        namoptions; ``write_inputs`` then copies those files into the experiment
        dir (and derives the matching &WALLS counts) rather than re-running the
        Fortran. The STL is still used for the cheap facet geometry
        (facets.inp/facetarea.inp), so the from-STL path is fully intact when
        ``precomputed_geom_dir`` is left unset.
        """
        root = pathlib.Path(precomputed_geom_dir)
        if not root.is_absolute():
            root = get_project_root() / root
        root = root.resolve()
        if not root.is_dir():
            raise FileNotFoundError(
                f"precomputed_geom_dir does not exist or is not a directory: {root}"
            )

        namoptions_path = (
            self.dirs.experiment_dir / f"namoptions.{self.dirs.experiment_name}"
        )
        namoptions = NamoptionsFile(namoptions_path)

        meta_path = root / "geom_meta.json"
        if meta_path.exists():
            self._validate_precomputed_geometry_grid(meta_path, namoptions)
        else:
            logger.warning(
                "Using precomputed geometry from %s without geom_meta.json; grid "
                "consistency with the current itot/jtot/ktot cannot be verified. "
                "Ensure these files were generated for the active domain.",
                root,
            )

        # gen_geom/geom_path live in &INPS; geom_path must be whitespace-free
        # because the preprocessing namoptions reader strips all whitespace from
        # values (so the path cannot contain spaces).
        namoptions.set_value("INPS", "gen_geom", ".false.")
        namoptions.set_value("INPS", "geom_path", str(root))
        namoptions.write()
        logger.info(
            "Using precomputed uDALES geometry from %s (gen_geom=.false.)", root
        )

    def _validate_precomputed_geometry_grid(
        self, meta_path: pathlib.Path, namoptions: NamoptionsFile
    ) -> None:
        """Raise if the precomputed bundle's grid differs from the active grid."""
        with open(meta_path) as f:
            meta = json.load(f)
        grid = meta.get("grid", {})
        mismatches = []
        for key in ("itot", "jtot", "ktot"):
            expected = grid.get(key)
            actual = namoptions.get_value_as_int("DOMAIN", key)
            if (
                expected is not None
                and actual is not None
                and int(expected) != int(actual)
            ):
                mismatches.append(f"{key}: bundle={expected} vs current={actual}")
        if mismatches:
            raise ValueError(
                "Precomputed geometry grid does not match the active domain ("
                + "; ".join(mismatches)
                + f"). Regenerate the bundle in {meta_path.parent} for this grid "
                "(see save_precomputed_geometry), or unset precomputed_geom_dir "
                "to run preprocessing from the STL."
            )

    def _apply_discrepancy_settings(self, params: xarray.Dataset | None) -> None:
        # Always resolve against construction-time defaults, never the last call.
        values = dict(self._discrepancy_defaults)
        if self.model_discrepancy.get("enabled", False) and params is not None:
            supplied = extract_discrepancy_coefficients(params)
            values.update(
                {name: value for name, value in supplied.items() if name in params}
            )
        self._discrepancy_metadata = write_model_discrepancy(
            self.dirs.experiment_dir / f"namoptions.{self.dirs.experiment_name}",
            self.model_discrepancy,
            xarray.Dataset(values),
        )

    def prepare_solver(self, *, prepare_tools: bool = False) -> None:
        """Prepare one verified solver variant before dispatching member workers."""
        enabled = bool(self.model_discrepancy.get("enabled", False))
        if (
            self._prepared_variant == enabled
            and (not prepare_tools or self._prepared_tools)
            and self.dirs.solver_executable is not None
            and validate_solver(self.dirs.solver_executable, enabled)
        ):
            return
        executable = prepare_solver(
            discrepancy_enabled=enabled,
            source_dir=UDALES_PATH,
            prepare_tools=prepare_tools,
        )
        self.dirs.solver_executable = executable
        self.dirs.udales_root_path = solver_source_dir(executable)
        self._prepared_variant = enabled
        self._prepared_tools = prepare_tools
        create_config_sh(self.dirs, self.matlab_bin, self.ncpu)

    def _record_discrepancy(self, result: xarray.Dataset) -> None:
        if self._discrepancy_metadata is None:
            return
        metadata = dict(self._discrepancy_metadata)
        diagnostics = (
            self.dirs.output_dir
            / self.dirs.experiment_name
            / f"sgs_discrepancy.{self.dirs.experiment_name}.txt"
        )
        if diagnostics.exists():
            metadata["native_diagnostics"] = diagnostics.read_text()
        if self.dirs.solver_executable is not None:
            metadata["solver_executable"] = str(self.dirs.solver_executable)
            provenance = self.dirs.solver_executable.parent.parent / "capability.json"
            if provenance.exists():
                metadata["build_provenance"] = json.loads(provenance.read_text())
        payload = json.dumps(metadata, sort_keys=True)
        result.attrs["model_discrepancy"] = payload
        (self.dirs.experiment_dir / "model_discrepancy.json").write_text(payload)

    def run_preprocessing(self, python_or_matlab: str = "python") -> None:
        """Run preprocessing."""

        self._apply_discrepancy_settings(None)
        self.prepare_solver(prepare_tools=True)
        logger.info("Running preprocessing...")

        clean_temp_dir(self.dirs)
        self._clean_output()

        if python_or_matlab == "python":
            # Use Python-based preprocessing script
            script_path = _script_dir / "write_inputs.sh"

            command = [
                "bash",
                str(script_path),
                str(self.dirs.experiment_dir),
            ]
            env = os.environ.copy()
            # Set environment variables needed by the script
            env["DA_EXPDIR"] = str(self.dirs.experiment_base_dir)
            env["DA_TOOLSDIR"] = str(
                pathlib.Path(self.dirs.udales_root_path).joinpath("tools")
            )
            _augment_runtime_library_paths(env)

        elif python_or_matlab == "matlab":
            if self.matlab_bin is None:
                raise ValueError(
                    "MATLAB preprocessing needs matlab_bin (the path to your MATLAB "
                    "binary); set model.forward_model.matlab_bin."
                )
            # Use MATLAB-based preprocessing script
            command = [
                "bash",
                str(
                    pathlib.Path(self.dirs.udales_root_path).joinpath(
                        "tools", "write_inputs.sh"
                    )
                ),
                str(self.dirs.experiment_dir),
            ]
            # Add MATLAB bin directory to PATH so the script can find 'matlab'
            env = os.environ.copy()
            matlab_bin_dir = str(pathlib.Path(self.matlab_bin).parent)
            env["PATH"] = f"{matlab_bin_dir}:{env.get('PATH', '')}"
            _augment_runtime_library_paths(env)

        try:
            subprocess.run(
                command, check=True, env=env, stdout=self.stdout, stderr=self.stderr
            )
        except subprocess.CalledProcessError as exc:
            if python_or_matlab != "python":
                raise
            log_path = self.dirs.experiment_dir / (
                f"write_inputs.{self.dirs.experiment_name}.log"
            )
            details = (
                "\n".join(log_path.read_text().splitlines()[-60:])
                if log_path.is_file()
                else ""
            )
            raise RuntimeError(
                f"uDALES preprocessing failed; see {log_path}\n{details}"
            ) from exc

        # Wait for MATLAB preprocessing to complete if using MATLAB
        if python_or_matlab == "matlab":
            time.sleep(90)

        logger.info("Preprocessing completed.")

    @property
    def forecast_window_replay_enabled(self) -> bool:
        return bool(self.model_discrepancy.get("enabled", False))

    def begin_forecast_window(self) -> None:
        """Pin native hidden state and mutable inputs for an assimilation window."""
        if not self.forecast_window_replay_enabled:
            return
        if getattr(self, "_forecast_window_original", None) is not None:
            raise RuntimeError("A discrepancy forecast window is already active")
        checkpoint = WindowCheckpoint.capture(self)
        self._forecast_window_original: WindowCheckpoint | None = checkpoint
        self._forecast_window_start: WindowCheckpoint | None = checkpoint

    def restore_forecast_window(self) -> None:
        checkpoint = getattr(self, "_forecast_window_start", None)
        if checkpoint is not None:
            checkpoint.restore(self)
            clean_output_dir(self.dirs)

    def _prepare_end_forecast_window(self, commit: bool) -> None:
        original = getattr(self, "_forecast_window_original", None)
        if original is None:
            return
        if commit:
            validate_carry(self, required=True)
            self._elapsed_time = read_elapsed_time(self.dirs, self._elapsed_time)
        else:
            original.restore(self)
            clean_output_dir(self.dirs)

    def _release_forecast_window(self) -> None:
        original = getattr(self, "_forecast_window_original", None)
        if original is None:
            return
        self._forecast_window_original = None
        self._forecast_window_start = None
        if original is not None:
            try:
                original.remove()
            except OSError:
                # The endpoint is already accepted (or rollback complete).
                # Scratch cleanup must never turn a successful transaction into
                # an unrollbackable half-commit across ensemble members.
                logger.warning(
                    "Could not remove window checkpoint %s",
                    original.root,
                    exc_info=True,
                )

    def end_forecast_window(self, commit: bool) -> None:
        self._prepare_end_forecast_window(commit)
        self._release_forecast_window()

    def run_single(
        self,
        state: Optional[xarray.Dataset] = None,
        params: Optional[xarray.Dataset] = None,
        sim_name: Optional[str] = "state",
    ) -> xarray.Dataset:
        # Also restore inside workers: retries must never inherit a prior
        # attempt's endpoint, even when the caller already restored the parent.
        self.restore_forecast_window()
        try:
            return self._run_single(state=state, params=params, sim_name=sim_name)
        except BaseException:
            self.restore_forecast_window()
            raise

    def _run_single(
        self,
        state: Optional[xarray.Dataset] = None,
        params: Optional[xarray.Dataset] = None,
        sim_name: Optional[str] = "state",
    ) -> xarray.Dataset:
        """Run the forward model.

        If ``state`` is None, run a cold start (with optional spinup). trestart
        is enabled so the run produces an end-of-run restart that is persisted
        as this member's warmstart *carry* (see :mod:`.utils.warm_start_utils`).

        If ``state`` is provided, run a warm start from that state without
        spinup. The carry from this member's previous run — holding the real
        subgrid fields (e120/ekm/thl0/...) — is reused as the restart template
        when available, with only u/v/w/pres overwritten from ``state``; this
        avoids the turbulence re-spin-up that resetting those fields to the
        cold-start template would cause. When no carry exists (e.g. a state
        loaded from disk), it falls back to the tiny cold-start template.

        Either way the run emits a fresh carry for the next warm start. The
        subgrid fields stay on disk in the carry and never enter ``result``.
        """
        # Start each attempt from an empty per-member execution directory. A
        # failed uDALES process bypasses BaseForwardModel.__call__'s post-run
        # cleanup, so its partial fielddumps (possibly from a different grid)
        # would otherwise be picked up by the next ESMDA forecast.
        #
        # This must happen here, before fetch_carry/_prepare_warmstart stage a
        # restart in the execution directory. Moving it into _run_executable
        # would delete that staged restart and break warm starts.
        self._apply_discrepancy_settings(params)
        self.prepare_solver()
        clean_output_dir(self.dirs)

        warm_start = state is not None
        # Refresh the physical clock from disk before anything reads it: in a
        # parallel ensemble this object was just unpickled into a fresh worker,
        # so the in-memory value is whatever was captured at submit time.
        self._elapsed_time = read_elapsed_time(self.dirs, self._elapsed_time)
        # Runs BEFORE the namoptions snapshot on purpose: the &DRIVER / nudging
        # keys it writes must survive the post-run `_restore_namoptions`.
        self._apply_inflow_settings(params=params, warm_start=warm_start)
        window_runtime = self._window_runtime(warm_start)

        saved_spinup_time = self.spinup_time
        saved_namoptions = self._snapshot_namoptions()
        try:
            if state is None:
                set_trestart(self.dirs)
                self._run_executable()
                result = self._load_and_postprocess_state()
                self._record_discrepancy(result)
                store_carry(self.dirs)
            else:
                self.spinup_time = 0.0
                self._rewrite_runtime(self._simulation_time)
                set_trestart(self.dirs)
                carry_file = fetch_carry(self.dirs)
                template_file: pathlib.Path | None
                if carry_file is not None:
                    template_file = carry_file
                else:
                    self._ensure_warmstart_template()
                    template_file = self.warmstart_template_file
                self._prepare_warmstart(state, template_file=template_file)
                self._run_executable()
                # Loaded now: the cleanup below deletes the fielddumps a lazy
                # state (``lazy_output``) would still read.
                result = self._load_and_postprocess_state().load()
                self._record_discrepancy(result)
                # Capture the carry (newest restart by mtime) before the
                # timestamp-based cleanup, which would otherwise keep the
                # restored carry over the freshly written one when the cold
                # start's restart timestamp (sim+spinup) exceeds this window's
                # (sim).
                store_carry(self.dirs)
                clean_output_except_warmstart_files(self.dirs)
                remove_old_warmstart_files(self.dirs)

            # Advance the member's physical clock only on success, and persist
            # it: a parallel ensemble runs this in a forkserver worker whose
            # attribute mutations die with the process, so the file is the only
            # copy that reaches the next window.
            #
            # A failed run simulated nothing, so its clock is deliberately left
            # where it was. Note that the member is then resampled from a donor
            # whose flow is one window ahead — `EnsembleForwardModel.run_ensemble`
            # copies the donor's clock across alongside its warmstart carry, so
            # the two stay in step (without that the substituted member would be
            # permanently offset from the state it is carrying).
            self._elapsed_time += window_runtime
            if self.forecast_window_replay_enabled:
                validate_carry(self, required=True)
            if (
                is_inlet_turbulence_enabled(self.inlet_turbulence)
                or self.forecast_window_replay_enabled
            ):
                # Guarded: with the knob off nothing reads the clock, and the
                # disabled path must not drop a file into the experiment dir
                # (AGENTS.md strict no-op rule).
                write_elapsed_time(self.dirs, self._elapsed_time)
            return result
        finally:
            self.spinup_time = saved_spinup_time
            self._restore_namoptions(saved_namoptions)

    def _run_executable(self) -> None:
        """Invoke the uDALES executable via LOCAL_EXECUTE_SCRIPT."""
        logger.info("Running forward model...")
        command = [
            "bash",
            str(LOCAL_EXECUTE_SCRIPT),
            str(self.dirs.experiment_dir),
        ]
        env = os.environ.copy()
        _augment_runtime_library_paths(env)
        log_path = (
            self.dirs.output_dir
            / self.dirs.experiment_name
            / f"run.{self.dirs.experiment_name}.log"
        )
        run_with_dt_watchdog(
            command,
            env=env,
            log_path=log_path,
            check=self._instability_check,
            stdout=self.stdout,
            stderr=self.stderr,
        )

    def _read_fielddump(self) -> xarray.Dataset:
        """Load the fielddump, reassembling the MPI domain decomposition.

        uDALES decomposes the domain across ranks (here nprocx=NCPU, nprocy=1;
        see utils.ncpu_utils) and writes one fielddump per rank,
        ``fielddump.<procx>.<procy>.<expnr>.nc``, each holding a sub-domain slab
        with globally-correct coordinates (modstat_nc.f90:writestat_dims_nc).

        The shell ``gather_outputs.sh`` is supposed to merge these into a single
        ``fielddump.<expnr>.nc``, but its NCO concat short-circuits when there is
        only one slab along a direction (nprocy=1 -> the y-pass is a no-op, which
        in turn starves the x-pass), so for any multi-rank run the merged file is
        never produced. Reading rank 0 alone then yields a single strip.

        Strategy: prefer a genuine merged file if one exists; otherwise stitch
        the per-rank slabs ourselves along the (x-only) decomposition. With
        ``lazy_output`` the files are opened as dask arrays, one frame per
        block, and nothing is read until the caller computes or writes the
        state (which may rechunk it).
        """
        out_dir = self.dirs.output_dir / self.dirs.experiment_name
        expnr = self.dirs.experiment_name
        chunks = {"time": 1} if self.lazy_output else None

        merged_file = out_dir / f"fielddump.{expnr}.nc"
        if merged_file.exists():
            return xarray.open_dataset(merged_file, engine="netcdf4", chunks=chunks)

        per_rank = sorted(out_dir.glob(f"fielddump.*.*.{expnr}.nc"))
        if not per_rank:
            raise FileNotFoundError(
                f"No fielddump output found in {out_dir} "
                f"(neither merged fielddump.{expnr}.nc nor per-rank "
                f"fielddump.*.*.{expnr}.nc)."
            )

        if len(per_rank) == 1:
            # Single rank -> the lone slab already spans the full domain.
            return xarray.open_dataset(per_rank[0], engine="netcdf4", chunks=chunks)

        slabs = [
            xarray.open_dataset(f, engine="netcdf4", chunks=chunks) for f in per_rank
        ]
        state = self._stitch_x_decomposition(slabs)
        if chunks:
            # One chunk across x per frame, not one per rank's slab.
            state = state.chunk({d: -1 for d in ("xt", "xm") if d in state.dims})
        return state

    @staticmethod
    def _stitch_x_decomposition(slabs: list) -> xarray.Dataset:
        """Reassemble x-decomposed (nprocy=1) fielddump slabs into one field.

        uDALES uses a staggered C-grid: cell-centred fields (and v/w/pres/
        scalars) live on ``xt`` while ``u`` lives on the face grid ``xm``. Both
        x-axes co-vary across ranks, so ``combine_by_coords`` mis-detects a 2-D
        ``xt x xm`` tiling and broadcasts every variable across the *other*
        x-axis (e.g. u -> (xt, time, zt, yt, xm)), exploding memory and yielding
        a garbled field. Instead concatenate each variable along the single
        x-dimension it actually carries, then merge.
        """
        slabs = sorted(slabs, key=lambda d: float(d["xt"].values.min()))
        template = slabs[0]
        parts = []
        for xdim in ("xt", "xm"):
            names = [v for v in template.data_vars if xdim in template[v].dims]
            if names:
                parts.append(
                    xarray.concat(
                        [d[names] for d in slabs],
                        dim=xdim,
                        data_vars="all",
                        coords="minimal",
                        compat="override",
                    )
                )
        combined = (
            parts[0]
            if len(parts) == 1
            else xarray.merge(parts, compat="override", combine_attrs="override")
        )
        return combined

    def _load_and_postprocess_state(self) -> xarray.Dataset:
        """Load fielddump output, shift coordinates, trim spinup outputs."""
        state = self._read_fielddump()

        if self.bounds is not None:
            x_offset = self.bounds[0][0]
            y_offset = self.bounds[1][0]
            z_offset = self.bounds[2][0]
            coord_updates = {}
            for coord_name, offset in [
                ("xt", x_offset),
                ("xm", x_offset),
                ("yt", y_offset),
                ("ym", y_offset),
                ("zt", z_offset),
                ("zm", z_offset),
            ]:
                if coord_name in state.coords:
                    coord_updates[coord_name] = state.coords[coord_name].values + offset
            if coord_updates:
                state = state.assign_coords(coord_updates)
        state = self._crop_outflow_buffer(state)

        # uDALES emits fielddump at t ∈ {tf, 2·tf, …, k·tf} with
        # k = floor(runtime/tf); it does not emit a frame at t=0. So the
        # number of post-spinup frames to discard is floor(spinup/tf),
        # never round(): for spinup=15, tf=2, round(7.5)=8 would drop one
        # too many (frames at t=2..14 are only seven frames).
        if self.spinup_time > 0 and self.output_frequency is not None:
            spinup_outputs = int(self.spinup_time / self.output_frequency)
            if state.sizes.get("time", 0) > spinup_outputs:
                state = state.isel(time=slice(spinup_outputs, None))
                # Frames after the spinup sit in (0, simulation_time].
                if "time" in state.coords:
                    state = state.assign_coords(time=state.time - self.spinup_time)

        if (
            self._simulation_time is not None
            and self.output_frequency is not None
            and state.sizes.get("time", 0) > 0
        ):
            expected_outputs = int(self._simulation_time / self.output_frequency)
            actual = state.sizes["time"]
            if actual > expected_outputs:
                state = state.isel(time=slice(-expected_outputs, None))
            elif actual < expected_outputs:
                raise RuntimeError(
                    f"uDALES produced {actual} fielddump frames, expected "
                    f"{expected_outputs} "
                    f"(simulation_time={self._simulation_time}, "
                    f"output_frequency={self.output_frequency}, "
                    f"spinup_time={self.spinup_time}, "
                    f"runtime={self._simulation_time + self.spinup_time})."
                )
            # uDALES stamps each dump with the time of the first step past its
            # target (e.g. 1.076 s), different in every member. Label the frames
            # with the targets (dt, 2·dt, …, simulation_time), the axis pypalm
            # and pylbm return, so states align across members and backends.
            state = state.assign_coords(
                time=(np.arange(state.sizes["time"], dtype=float) + 1)
                * float(self.output_frequency)
            )

        return state

    def _snapshot_namoptions(self) -> str:
        """Return the full text of the namoptions file for later restore."""
        namoptions_path = (
            self.dirs.experiment_dir / f"namoptions.{self.dirs.experiment_name}"
        )
        return namoptions_path.read_text()

    def _restore_namoptions(self, text: str) -> None:
        """Restore the namoptions file from a previously captured snapshot."""
        namoptions_path = (
            self.dirs.experiment_dir / f"namoptions.{self.dirs.experiment_name}"
        )
        namoptions_path.write_text(text)

    def _rewrite_runtime(self, runtime: float | None) -> None:
        """Write ``RUN/runtime`` to namoptions; no-op when runtime is None."""
        if runtime is None:
            return
        namoptions_path = (
            self.dirs.experiment_dir / f"namoptions.{self.dirs.experiment_name}"
        )
        namoptions = NamoptionsFile(namoptions_path)
        namoptions.set_value("RUN", "runtime", runtime)
        namoptions.write()

    def _prepare_warmstart(
        self, state: xarray.Dataset, template_file: pathlib.Path | None = None
    ) -> None:
        """Fill ``template_file`` with ``state``'s flow and arm warm start flags.

        ``template_file`` is the restart file whose u/v/w/pres are overwritten
        from ``state`` while its other records (subgrid fields, ...) are kept.
        It is the carry restart when one is available, otherwise the tiny
        cold-start template. The filled file is placed in ``output_dir/{exp}``
        (if not already there) so ``set_warm_start`` can point ``startfile`` at
        it.
        """
        if template_file is None:
            template_file = self.warmstart_template_file
        if template_file is None:
            raise RuntimeError(
                "No warmstart template available; call _ensure_warmstart_template "
                "or fetch_carry first."
            )
        # Strip ``time`` so the warmstart's timee is written as 0. uDALES
        # treats RUN/runtime as an absolute end-time: leaving the previous
        # run's end-time in the state causes timee >= runtime and the
        # simulation dies with SIGILL before producing any output.
        state_for_warmstart = state
        if "time" in state_for_warmstart.dims:
            state_for_warmstart = state_for_warmstart.isel(time=-1)
        if "time" in state_for_warmstart.coords:
            state_for_warmstart = state_for_warmstart.drop_vars("time")
        state_for_warmstart = self._pad_outflow_buffer(state_for_warmstart)
        if self.model_discrepancy.get("enabled", False):
            stage_discrepancy_warmstart(state_for_warmstart, self.dirs, template_file)
        else:
            update_warmstart_file_from_xarray(
                state_for_warmstart,
                self.dirs,
                warmstart_file=template_file,
            )
            dest = self.dirs.output_dir / self.dirs.experiment_name / template_file.name
            if template_file.resolve() != dest.resolve():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(template_file, dest)
        set_warm_start(self.dirs)

    def clear_warmstart_carry(self) -> None:
        """Discard this member's persisted warmstart carry (e.g. before a run)."""
        clear_carry(self.dirs)

    def _ensure_warmstart_template(self) -> None:
        """Create a warmstart template via a short cold-start if missing."""
        if (
            self.warmstart_template_file is not None
            and self.warmstart_template_file.exists()
        ):
            return

        namoptions_path = (
            self.dirs.experiment_dir / f"namoptions.{self.dirs.experiment_name}"
        )
        original_namoptions_text = namoptions_path.read_text()
        namoptions = NamoptionsFile(namoptions_path)

        dtmax_str = namoptions.get_value("RUN", "dtmax")
        short_runtime = float(dtmax_str) if dtmax_str else 1.0

        try:
            namoptions.set_value("RUN", "runtime", short_runtime)
            namoptions.set_value("RUN", "trestart", short_runtime)
            namoptions.set_value("RUN", "lwarmstart", ".false.")
            namoptions.write()

            self._run_executable()
            self._capture_template_from_output()
        finally:
            namoptions_path.write_text(original_namoptions_text)
            self._clean_output()

    def _capture_template_from_output(self) -> None:
        """Harvest the restart file produced by the last run as the template."""
        self._warmstart_template_dir.mkdir(parents=True, exist_ok=True)
        filename = identify_generated_warmstart_file(self.dirs)
        template_path = self._warmstart_template_dir / filename
        template_path.unlink(missing_ok=True)
        src = self.dirs.output_dir / self.dirs.experiment_name / filename
        shutil.copy(src, template_path)
        if self.model_discrepancy.get("enabled", False):
            # Keep every rank's hidden fields for state-only warm starts too.
            prefix = filename.split("_", 1)[0]
            for rank_file in src.parent.glob(f"{prefix}_*_*.*"):
                if rank_file.name != filename:
                    shutil.copy(
                        rank_file, self._warmstart_template_dir / rank_file.name
                    )
        self.warmstart_template_file = template_path

    def disable_spinup(self) -> None:
        """Disable spinup so subsequent runs use only simulation_time."""
        self.spinup_time = 0.0
        if self._simulation_time is not None:
            namoptions_path = (
                self.dirs.experiment_dir / f"namoptions.{self.dirs.experiment_name}"
            )
            namoptions = NamoptionsFile(namoptions_path)
            namoptions.set_value("RUN", "runtime", self._simulation_time)
            namoptions.write()


UdalesForwardModel = ForwardModel
