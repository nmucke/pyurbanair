"""The IBM geometry preprocessor: its compile uses the same macOS linker flags
as the solver build, it refuses roofs in the top cell, and its patched
(linear-time) facet matching writes byte-identical files to upstream's."""

import shlex
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import trimesh
from pyudales import UDALES_PATH
from pyudales.python_udgeom import ibm

TOOLS = UDALES_PATH / "tools"
RUN = subprocess.run  # the tests below replace subprocess.run; git apply uses this


def test_ibm_compile_receives_native_linker_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    experiment = tmp_path / "experiment"
    experiment.mkdir()
    mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        faces=[[0, 1, 2]],
        process=False,
    )
    grid = np.array([0.0, 1.0])
    native_env = {"LDFLAGS": "-B/usr/bin/", "PATH": "/usr/bin"}
    monkeypatch.setattr(ibm, "_build_environment", lambda compiler: native_env)
    monkeypatch.setattr(ibm.os, "chdir", lambda path: None)
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def capture(command: list[str], **kwargs: Any) -> Any:
        if command[0] == "git":  # patching the copied sources
            return RUN(command, **kwargs)
        calls.append((command, kwargs))
        raise RuntimeError("compile intercepted")

    monkeypatch.setattr(ibm.subprocess, "run", capture)
    with pytest.raises(RuntimeError, match="compile intercepted"):
        ibm.write_ibm_files_using_fortran(
            TR=mesh,
            xgrid_u=grid,
            ygrid_u=grid,
            zgrid_u=grid,
            xgrid_v=grid,
            ygrid_v=grid,
            zgrid_v=grid,
            xgrid_w=grid,
            ygrid_w=grid,
            zgrid_w=grid,
            xgrid_c=grid,
            ygrid_c=grid,
            zgrid_c=grid,
            fpath=str(experiment),
            dx=1.0,
            dy=1.0,
            itot=2,
            jtot=2,
            ktot=2,
            stl_ground=False,
            diag_neighbs=False,
            periodic_x=False,
            periodic_y=False,
            toolsdir=str(TOOLS),
        )

    command, kwargs = calls[0]
    assert command[0] == "gfortran"
    assert "-B/usr/bin/" in command
    assert kwargs["env"] == native_env
    assert kwargs["cwd"] == str(experiment)


@pytest.mark.parametrize(  # type: ignore[misc]
    "nz, refused", [(4, True), (5, True), (6, False)]
)
def test_ibm_refuses_roofs_in_the_top_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nz: int, refused: bool
) -> None:
    """A 10 m roof under a lid of nz 2.5 m cells: upstream reads past its arrays
    unless the roof stays 1.5 cells under the lid (checked with -fcheck=bounds)."""
    roof = trimesh.Trimesh(
        vertices=[[0, 0, 10], [1, 0, 10], [0, 1, 10]], faces=[[0, 1, 2]], process=False
    )
    zh = np.arange(nz) * 2.5
    monkeypatch.setattr(ibm.os, "chdir", lambda path: None)

    def compile_intercepted(command: list[str], **kwargs: Any) -> Any:
        if command[0] == "git":  # patching the copied sources
            return RUN(command, **kwargs)
        raise RuntimeError("compile intercepted")

    monkeypatch.setattr(ibm.subprocess, "run", compile_intercepted)
    grid = np.array([0.5, 1.5])
    expected = (ValueError, "1.5 cells") if refused else (RuntimeError, "intercepted")
    with pytest.raises(expected[0], match=expected[1]):
        ibm.write_ibm_files_using_fortran(
            TR=roof,
            xgrid_u=grid,
            ygrid_u=grid,
            zgrid_u=zh + 1.25,
            xgrid_v=grid,
            ygrid_v=grid,
            zgrid_v=zh + 1.25,
            xgrid_w=grid,
            ygrid_w=grid,
            zgrid_w=zh,
            xgrid_c=grid,
            ygrid_c=grid,
            zgrid_c=zh + 1.25,
            fpath=str(tmp_path),
            dx=1.0,
            dy=1.0,
            itot=2,
            jtot=2,
            ktot=nz,
            stl_ground=False,
            diag_neighbs=False,
            periodic_x=False,
            periodic_y=False,
            toolsdir=str(TOOLS),
        )


def _scene() -> trimesh.Trimesh:
    """A 2 m ground mesh with an aligned and a 30-degree rotated building."""
    x, y = np.meshgrid(np.arange(0, 41, 2.0), np.arange(0, 33, 2.0), indexing="ij")
    ground = trimesh.Trimesh(
        vertices=np.c_[x.ravel(), y.ravel(), np.zeros(x.size)],
        faces=[
            f
            for i in range(20)
            for j in range(16)
            for f in (
                [i * 17 + j, (i + 1) * 17 + j, (i + 1) * 17 + j + 1],
                [i * 17 + j, (i + 1) * 17 + j + 1, i * 17 + j + 1],
            )
        ],
        process=False,
    )
    aligned = trimesh.creation.box(extents=[8.0, 6.0, 7.0])
    aligned.apply_translation([10.0, 10.0, 3.5])
    rotated = trimesh.creation.box(extents=[10.0, 4.0, 10.0])
    rotated.apply_transform(
        trimesh.transformations.rotation_matrix(np.pi / 6, [0, 0, 1])
    )
    rotated.apply_translation([27.0, 20.0, 5.0])
    return trimesh.util.concatenate([ground, aligned, rotated])


@pytest.mark.integration  # type: ignore[misc]
def test_patched_facet_matching_matches_upstream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """solver_extensions/ibm_preproc changes only the cost: every IBM file is
    byte-identical to upstream's preprocessor on the same inputs."""
    itot, jtot, ktot = 40, 32, 16
    xh, yh, zh = (np.arange(n + 1, dtype=float) for n in (itot, jtot, ktot))
    xf, yf, zf = (h[:-1] + 0.5 for h in (xh, yh, zh))
    patched, upstream = tmp_path / "patched", tmp_path / "upstream"
    patched.mkdir()
    upstream.mkdir()
    monkeypatch.chdir(tmp_path)
    inputs = ["inmypoly_inp_info.txt", "faces.txt", "vertices.txt"]
    inputs += ["zhgrid.txt", "zfgrid.txt"]

    def keep_inputs(command: list[str], **kwargs: Any) -> Any:
        if command == ["./IBM_preproc.exe"]:  # ibm.py deletes them afterwards
            for name in inputs:
                (upstream / name).write_bytes((patched / name).read_bytes())
        return RUN(command, **kwargs)

    monkeypatch.setattr(ibm.subprocess, "run", keep_inputs)
    ibm.write_ibm_files_using_fortran(
        TR=_scene(),
        xgrid_u=xh[:-1],
        ygrid_u=yf,
        zgrid_u=zf,
        xgrid_v=xf,
        ygrid_v=yh[:-1],
        zgrid_v=zf,
        xgrid_w=xf,
        ygrid_w=yf,
        zgrid_w=zh[:-1],
        xgrid_c=xf,
        ygrid_c=yf,
        zgrid_c=zf,
        fpath=str(patched),
        dx=1.0,
        dy=1.0,
        itot=itot,
        jtot=jtot,
        ktot=ktot,
        stl_ground=True,
        diag_neighbs=True,
        periodic_x=False,
        periodic_y=True,
        toolsdir=str(TOOLS),
    )

    monkeypatch.undo()
    fortran = TOOLS / "IBM/IBM_preproc_fortran"
    sources = [
        "in_mypoly_functions.f90",
        "boundaryMasking.f90",
        "matchFacetsCells.f90",
        "IBM_preproc_io.f90",
        "IBM_preproc_main.f90",
    ]
    env = ibm._build_environment("gfortran")
    RUN(
        ["gfortran", "-O3", "-fopenmp", f"-J{upstream}", f"-I{upstream}"]
        + [str(fortran / s) for s in sources]
        + shlex.split(env.get("LDFLAGS", ""))
        + ["-o", "IBM_preproc.exe"],
        check=True,
        cwd=upstream,
        env=env,
    )
    RUN(["./IBM_preproc.exe"], check=True, cwd=upstream, capture_output=True)

    outputs = sorted(
        p.name
        for p in upstream.glob("*.txt")
        if p.name not in inputs and p.stat().st_size > 0
    )
    assert {"facet_sections_u.txt", "fluid_boundary_c.txt", "solid_w.txt"} <= set(
        outputs
    )
    for name in outputs:
        assert (patched / name).read_bytes() == (upstream / name).read_bytes(), name
