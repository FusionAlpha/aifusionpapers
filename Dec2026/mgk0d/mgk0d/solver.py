"""Public configuration and result contract for the reduced solver."""

from collections.abc import Mapping
from copy import deepcopy
from numbers import Integral
from time import perf_counter

import numpy as np
from mgk._struct import Struct
from mgk.internal.configuration import build_config

from ._model import MillerApar, basis


def solve(config):
    """Find one unstable root near solver.frequencyGuess (rad/s, as in MGK)."""
    return _solve(config)[0]


def _solve(config, *, model=None, prepare_scan=False, seed=None, derivative=None):
    started = perf_counter()
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping")
    data = deepcopy(dict(config))
    options = Struct(
        basisCount=3,
        quadratureOrder=48,
        width=2.5,
        profile=False,
        precision="double",
        cpuThreads=0,
        passingElectronCurrent="wigner",
    )
    reduced = data.pop("reduced", {})
    if not isinstance(reduced, Mapping):
        raise TypeError("config.reduced must be a mapping")
    unknown = set(reduced) - set(options)
    if unknown:
        raise ValueError(f"Unknown reduced settings: {', '.join(sorted(unknown))}")
    options.update(reduced)
    for name, minimum in (("basisCount", 1), ("quadratureOrder", 4), ("cpuThreads", 0)):
        value = options[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or value < minimum
        ):
            raise ValueError(f"reduced.{name} must be an integer >= {minimum}")
    if (
        not np.isscalar(options.width)
        or not np.isrealobj(options.width)
        or not np.isfinite(options.width)
        or options.width <= 0
    ):
        raise ValueError("reduced.width must be positive")
    if not isinstance(options.profile, bool):
        raise TypeError("reduced.profile must be a bool")

    solver = data["solver"] = dict(data.get("solver") or {})
    solver.setdefault("useGpu", False)
    guess = solver.get("frequencyGuess")
    if isinstance(guess, (list, tuple)) and len(guess) == 2:
        solver["frequencyGuess"] = complex(*guess)
    data["model"] = dict(data.get("model") or {})
    data["model"].setdefault("mirrorConvention", "physical")
    cfg, normalized, normalization = build_config(data)
    if normalized.geometryModel not in ("s-alpha", "miller"):
        raise ValueError("mgk0d requires an up-down symmetric tokamak geometry")
    if normalized.tk != 0 or normalized.mirrorConvention != "physical":
        raise ValueError("mgk0d requires ballooningAngle=0 and the physical mirror")
    if normalized.bparallel:
        raise ValueError("mgk0d supports phi and aparallel")
    if normalized.aparallel and normalized.electronClosure != "kinetic":
        raise ValueError("electromagnetic mgk0d requires kinetic electrons")
    ion, electron = (
        normalized.species.items if len(normalized.species.items) == 2 else (None, None)
    )
    if (
        ion is None
        or ion.chargeNumber != 1
        or electron.chargeNumber != -1
        or not ion.kinetic
        or not np.isclose(cfg.physical.ionTemperature, electron.temperature)
    ):
        raise ValueError("mgk0d requires one kinetic singly charged ion and Ti=Te")
    if options.precision not in ("single", "double"):
        raise ValueError("reduced.precision must be single or double")
    if options.cpuThreads and normalized.useGpu:
        raise ValueError("set reduced.cpuThreads=0 when selecting CUDA")
    if options.precision == "single" and not (normalized.useGpu or options.cpuThreads):
        raise ValueError(
            "single precision requires CUDA or a positive reduced.cpuThreads"
        )
    if options.passingElectronCurrent not in ("wigner", "orbit"):
        raise ValueError("reduced.passingElectronCurrent must be wigner or orbit")
    configured = perf_counter()
    if model is None:
        model = MillerApar(
            normalized,
            width=options.width,
            n=options.quadratureOrder,
            count=options.basisCount,
            cuda=normalized.useGpu,
            profile=options.profile,
            precision=options.precision,
            ky_scan=prepare_scan,
            cpu_threads=options.cpuThreads,
        )
    else:
        model.update_ky(normalized.kt)
    if model.beta and options.passingElectronCurrent == "orbit":
        from ._orbit_current import passing_electron_current

        model.orbit_current = passing_electron_current(normalized, model)
        # Keep streaming and density intact. The zero velocity disables only
        # the first and second local velocity moments for passing electrons.
        drift, drive, stream, velocity, weight = model.passing[1]
        model.passing = list(model.passing)
        model.passing[1] = (drift, drive, stream, model.xp.zeros_like(velocity), weight)
    built = perf_counter()
    omega, vector, residual = model.solve(
        normalized.eigsGuess if seed is None else seed, derivative
    )
    solved = perf_counter()
    theta = np.linspace(normalized.thmin, normalized.thmax, normalized.nth)
    coefficients = model.transform @ (
        vector if model.xp is np else model.xp.asarray(vector)
    )
    if model.xp is not np:
        coefficients = coefficients.get()
    phi = (
        basis(theta / options.width, model.orders[model.phi]) @ coefficients[model.phi]
    )
    field_scale = phi[np.argmax(abs(phi))]
    if field_scale == 0:
        raise ValueError("cannot normalize a mode with zero electrostatic potential")
    aparallel = (
        (
            basis(theta / options.width, model.orders[model.apar])
            @ coefficients[model.apar]
            / field_scale
        )
        if model.beta
        else None
    )
    physical = omega * normalization.frequency
    cfg.reduced = options
    now = perf_counter()
    result = Struct(
        cfg=cfg,
        normalizedConfig=normalized,
        normalization=normalization,
        omega=omega,
        omegaPhysical=physical,
        frequencyHz=physical.real / (2 * np.pi),
        growthRate=physical.imag,
        residual=residual,
        precision=options.precision,
        residualTolerance=model.root_tolerance,
        matrixEvaluations=model.matrix_calls,
        fields=["phi", "aparallel"] if model.beta else ["phi"],
        theta=theta,
        phi=phi / field_scale,
        aparallel=aparallel,
        coefficients=coefficients / field_scale,
        usedGpu=normalized.useGpu,
        backend="cuda" if normalized.useGpu else "openmp" if model.openmp else "numpy",
        cpuThreads=model.openmp.actual_threads if model.openmp else None,
        runtime=now - started,
        timing=Struct(
            configuration=configured - started,
            construction=built - configured,
            solve=solved - built,
            output=now - solved,
            phases=model.timing,
        ),
    )
    return result, model


def solve_ky(config, wavenumbers, *, anchor):
    """Continue one root in both directions on a strictly ascending k_y grid (1/m)."""
    grid = np.asarray(wavenumbers, dtype=float)
    if (
        grid.ndim != 1
        or grid.size == 0
        or not np.all(np.isfinite(grid))
        or np.any(grid <= 0)
        or np.any(np.diff(grid) <= 0)
    ):
        raise ValueError(
            "wavenumbers must be a strictly ascending positive finite array"
        )
    if (
        not isinstance(anchor, Integral)
        or isinstance(anchor, bool)
        or not 0 <= anchor < len(grid)
    ):
        raise ValueError("anchor must index an element of wavenumbers")

    work = deepcopy(dict(config))
    physical = work.setdefault("physical", {})
    physical["binormalWavenumber"] = grid[anchor]
    result, model = _solve(work, prepare_scan=True)
    anchor_derivative = model.last_derivative
    results = [None] * len(grid)
    results[anchor] = result
    for step, stop in ((1, len(grid)), (-1, -1)):
        history = [anchor]
        derivative = anchor_derivative
        for index in range(anchor + step, stop, step):
            started = perf_counter()
            physical["binormalWavenumber"] = grid[index]
            latest = history[-1]
            previous = results[latest].omega
            seed = previous
            if len(history) > 1:
                earlier = history[-2]
                slope = (previous - results[earlier].omega) / (
                    grid[latest] - grid[earlier]
                )
                seed += slope * (grid[index] - grid[latest])
            try:
                result, _ = _solve(work, model=model, seed=seed, derivative=derivative)
            except ValueError:
                result, _ = _solve(work, model=model, seed=previous)
            result.runtime = perf_counter() - started
            results[index] = result
            derivative = model.last_derivative
            history.append(index)
    return results
