"""Order-of-convergence checking against a JSON reference file.

Errors and observed orders are compared to one shared reference, timings to one
entry per machine; a missing part is recorded instead of compared.
"""

import json
import platform
import re
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    AbstractApproxSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)


def get_cpu_model() -> str:
    """Best-effort human-readable CPU model (e.g. "Apple M5"), from OS sources.

    Returns:
        The CPU model string, or a generic platform identifier as a fallback.
    """
    if platform.system() == "Darwin":
        try:
            return subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    elif platform.system() == "Linux":
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    elif platform.system() == "Windows":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            return name.strip()
        except OSError:
            pass
    return platform.processor() or platform.machine() or "cpu"


def get_machine_info() -> dict[str, str]:
    """Identifies the machine running this test (hostname, OS and JAX device).

    Returns:
        The hostname, OS and release, JAX platform, and device kind (the CPU
        model on CPU, see :func:`get_cpu_model`).
    """
    device = scimba.devices()[0]
    device_kind = get_cpu_model() if device.platform == "cpu" else device.device_kind
    return {
        "hostname": platform.node(),
        "os": platform.system(),
        "os_version": platform.release(),
        "jax_platform": device.platform,
        "device_kind": device_kind,
    }


def machine_key(info: dict[str, str]) -> str:
    """Builds a JSON-key-safe, unique identifier for a machine.

    Args:
        info: the machine info dict returned by :func:`get_machine_info`.

    Returns:
        A sanitized string uniquely identifying the machine and its device.
    """
    raw = (
        f"{info['hostname']}__{info['os']}__{info['jax_platform']}"
        f"__{info['device_kind']}"
    )
    return re.sub(r"\W+", "_", raw)


def fit_order(dts: list[float], errors: list[float]) -> float:
    """Estimates the order of convergence from a log-log fit of error vs. dt.

    Args:
        dts: the time steps used in the convergence study.
        errors: the errors corresponding to each time step.

    Returns:
        The estimated order of convergence (slope of log(error) vs log(dt)).
    """
    slope, _ = np.polyfit(np.log(dts), np.log(errors), 1)
    return float(slope)


def compute_error_norms(
    key: scimba.xp.ndarray,
    space: AbstractApproxSpace,
    sampler: TensorizedSampler,
    exact_sol: Callable[..., scimba.xp.ndarray],
    t: float,
    n_error: int = 150_000,
) -> tuple[scimba.xp.ndarray, dict[str, float]]:
    """Relative L1, L2 and Linf errors of ``space`` against ``exact_sol`` at time ``t``.

    Args:
        key: the random key for sampling points.
        space: the approximation space of the solution.
        sampler: the sampler used to draw the points at which the error is
            evaluated.
        exact_sol: the exact solution, called as ``exact_sol(t, *args)`` where
            ``args`` are the interior sample's physical variables.
        t: the time at which to compute the error.
        n_error: the number of points to use for computing the error.

    Returns:
        the random key, and a dict with the "l1", "l2" and "linf" relative errors.
    """
    key, subkey = scimba.random.split(key)
    key, sample = sampler.sample(subkey, n_error)
    args = sample["interior"]

    variables = space.create_variables()
    all_together = ParamVecFunction.cat(variables)
    batched_func = all_together.vmap_on_physical_variables()
    u_pred = scimba.device_get(batched_func(space, *args))

    t_eval = scimba.xp.ones((n_error, 1)) * t
    u_exact = exact_sol(t_eval, *args)
    error = scimba.xp.abs(u_pred - u_exact)

    l1 = scimba.xp.mean(error) / scimba.xp.mean(scimba.xp.abs(u_exact))
    l2 = scimba.xp.sqrt(scimba.xp.mean(error**2)) / scimba.xp.sqrt(
        scimba.xp.mean(u_exact**2)
    )
    linf = scimba.xp.max(error) / scimba.xp.max(scimba.xp.abs(u_exact))

    return key, {"l1": float(l1), "l2": float(l2), "linf": float(linf)}


def compute_observed_orders(
    methods: list[str],
    nt_lists: dict[str, list[int]],
    time_domain: tuple[float, float],
    results: dict[str, dict[int, dict[str, float]]],
    expected_orders: dict[str, float],
    order_tolerance: float | dict[str, float],
    norms: tuple[str, ...] = ("l1", "l2", "linf"),
) -> tuple[dict[str, dict[str, float]], list[str]]:
    """Fits, prints and checks the observed order of convergence of every method.

    Args:
        methods: the names of the methods to check, in report order.
        nt_lists: the list of ``nt`` values swept for each method.
        time_domain: the ``(t0, tf)`` time domain, used to turn ``nt`` into ``dt``.
        results: ``results[method][nt]`` holds a dict with (at least) the entries
            named in ``norms``.
        expected_orders: the theoretical order of each method.
        order_tolerance: the max allowed gap between observed and expected order,
            one value or a per-method dict.
        norms: the error norms to check, must be keys of ``results[method][nt]``.

    Returns:
        ``(observed_orders, order_failures)``: the observed order for every
        method/norm, and human-readable messages for every method/norm whose
        observed order falls outside ``order_tolerance`` of its expected order.
    """
    observed_orders: dict[str, dict[str, float]] = {}
    order_failures: list[str] = []

    print("\n" + "=" * 70)
    print("Order-of-convergence check")
    print("=" * 70)
    for method in methods:
        nt_list = nt_lists[method]
        dts = [(time_domain[1] - time_domain[0]) / nt for nt in nt_list]
        observed_orders[method] = {}
        expected = expected_orders[method]
        tolerance = (
            order_tolerance[method]
            if isinstance(order_tolerance, dict)
            else order_tolerance
        )
        for norm in norms:
            errors = [results[method][nt][norm] for nt in nt_list]
            order = fit_order(dts, errors)
            observed_orders[method][norm] = order
            status = "OK" if abs(order - expected) <= tolerance else "FAIL"
            print(
                f"  {method:12s} {norm:>4s}: observed order = {order:5.2f}"
                f"  (expected {expected}, tol {tolerance})  [{status}]"
            )
            if status == "FAIL":
                order_failures.append(
                    f"{method}/{norm}: observed order {order:.2f} is not within "
                    f"{tolerance} of the expected order {expected}"
                )

    return observed_orders, order_failures


def compare_and_update_reference(
    json_path: Path,
    methods: list[str],
    nt_lists: dict[str, list[int]],
    expected_orders: dict[str, float],
    observed_orders: dict[str, dict[str, float]],
    results: dict[str, dict[int, dict[str, float]]],
    seed: int,
    error_rtol: float = 1e-3,
    error_atol: float = 1e-10,
    order_rtol: float = 1e-2,
    time_warn_ratio: float = 1.1,
    norms: tuple[str, ...] = ("l1", "l2", "linf"),
) -> tuple[list[str], list[str]]:
    """Compares errors/orders/timings against ``json_path``, recording it if absent.

    Args:
        json_path: path to the JSON reference file (read if present, written to
            if either its error/order or its timing part is missing).
        methods: the names of the methods to check, in report order.
        nt_lists: the list of ``nt`` values swept for each method.
        expected_orders: the theoretical order of each method.
        observed_orders: as returned by :func:`compute_observed_orders`.
        results: ``results[method][nt]`` holds a dict with the entries named in
            ``norms`` plus ``"time_seconds"``.
        seed: the RNG seed used for the sweep, recorded alongside the timings.
        error_rtol: relative tolerance for comparing errors against the reference.
        error_atol: absolute tolerance for comparing errors against the reference.
        order_rtol: relative tolerance for comparing observed orders against the
            reference (the absolute tolerance is fixed at 1e-2).
        time_warn_ratio: timings differing from the reference by more than this
            ratio (in either direction) are reported as warnings, never failures.
        norms: the error norms to check, must be keys of ``results[method][nt]``.

    Returns:
        ``(error_mismatches, timing_warnings)``: human-readable messages for
        every error/order discrepancy against the shared reference (callers
        typically treat these as failures), and for every timing outside
        ``time_warn_ratio`` of the per-machine reference (informational only).
    """
    machine_info = get_machine_info()
    this_machine_key = machine_key(machine_info)

    methods_entry = {
        method: {
            "nt_list": nt_lists[method],
            "expected_order": expected_orders[method],
            "observed_order": observed_orders[method],
            "results": {
                str(nt): {norm: results[method][nt][norm] for norm in norms}
                for nt in nt_lists[method]
            },
        }
        for method in methods
    }
    timing_entry = {
        **machine_info,
        "seed": seed,
        "methods": {
            method: {
                str(nt): results[method][nt]["time_seconds"] for nt in nt_lists[method]
            }
            for method in methods
        },
    }

    reference: dict = {}
    if json_path.exists():
        reference = json.loads(json_path.read_text())

    print("\n" + "=" * 70)
    print(f"Reference file check ({json_path.name}, machine={this_machine_key})")
    print("=" * 70)

    error_mismatches: list[str] = []
    timing_warnings: list[str] = []
    wrote_reference = False

    if "methods" in reference:
        ref_methods = reference["methods"]
        new_methods = [method for method in methods if method not in ref_methods]
        for method in new_methods:
            ref_methods[method] = methods_entry[method]
        if new_methods:
            msg = f"No shared error/order reference for: {', '.join(new_methods)}:"
            msg += " recording."
            print(msg)
            wrote_reference = True

        for method in methods:
            if method in new_methods:
                continue
            ref_method = ref_methods[method]

            for norm in norms:
                ref_order = ref_method["observed_order"][norm]
                new_order = observed_orders[method][norm]
                if not np.isclose(new_order, ref_order, rtol=order_rtol, atol=1e-2):
                    error_mismatches.append(
                        f"[{method}] observed order ({norm}) changed: "
                        f"reference={ref_order:.4f} -> new={new_order:.4f}"
                    )

            for nt in nt_lists[method]:
                ref_res = ref_method["results"][str(nt)]
                new_res = results[method][nt]

                for norm in norms:
                    ref_v, new_v = ref_res[norm], new_res[norm]
                    if not np.isclose(new_v, ref_v, rtol=error_rtol, atol=error_atol):
                        error_mismatches.append(
                            f"[{method}, nt={nt}] {norm} error changed: "
                            f"reference={ref_v:.6e} -> new={new_v:.6e}"
                        )

        if error_mismatches:
            print("Discrepancies found against the shared error/order reference:")
            for msg in error_mismatches:
                print(f"  - {msg}")
        else:
            print("Errors and observed orders match the shared reference.")
    else:
        print("No shared error/order reference yet: recording one.")
        reference["methods"] = methods_entry
        wrote_reference = True

    timings = reference.setdefault("timings", {})
    if this_machine_key in timings:
        ref_timing = timings[this_machine_key]
        new_timing_methods = [
            method for method in methods if method not in ref_timing["methods"]
        ]
        for method in new_timing_methods:
            ref_timing["methods"][method] = timing_entry["methods"][method]
        if new_timing_methods:
            print(
                f"No timing reference for: {', '.join(new_timing_methods)} "
                f"on machine {this_machine_key}: recording."
            )
            wrote_reference = True

        for method in methods:
            if method in new_timing_methods:
                continue
            for nt in nt_lists[method]:
                ref_t = ref_timing["methods"][method][str(nt)]
                new_t = results[method][nt]["time_seconds"]
                ratio = new_t / max(ref_t, 1e-9)
                if ratio > time_warn_ratio or ratio < 1.0 / time_warn_ratio:
                    timing_warnings.append(
                        f"[{method}, nt={nt}] time changed: "
                        f"reference={ref_t:.3f}s -> new={new_t:.3f}s "
                        f"(x{ratio:.2f}, tolerance={time_warn_ratio:.2f})"
                    )

        if timing_warnings:
            print("Timing warnings:")
            for msg in timing_warnings:
                print(f"  - {msg}")
        else:
            print(f"Timings match the stored reference for {this_machine_key}.")
    else:
        print(f"No timing reference for machine {this_machine_key}: recording one.")
        timings[this_machine_key] = timing_entry
        wrote_reference = True

    if wrote_reference:
        json_path.write_text(json.dumps(reference, indent=2, sort_keys=True) + "\n")
        print(f"Reference written to {json_path}")

    return error_mismatches, timing_warnings


def compare_and_update_single_nt_reference(
    json_path: Path,
    methods: list[str],
    nts: dict[str, int],
    results: dict[str, dict[str, float]],
    seed: int,
    error_rtol: float = 1e-3,
    error_atol: float = 1e-10,
    time_warn_ratio: float = 1.1,
    norms: tuple[str, ...] = ("l1", "l2", "linf"),
) -> tuple[list[str], list[str]]:
    """Compares errors/timings at a single ``nt`` per method against ``json_path``.

    Records the reference if absent; no order fit.

    Args:
        json_path: path to the JSON reference file (read if present, written to
            if either its error or its timing part is missing).
        methods: the names of the methods to check, in report order.
        nts: the ``nt`` used for each method (recorded alongside the reference,
            not itself compared).
        results: ``results[method]`` holds a dict with the entries named in
            ``norms`` plus ``"time_seconds"``.
        seed: the RNG seed used for the run, recorded alongside the timings.
        error_rtol: relative tolerance for comparing errors against the reference.
        error_atol: absolute tolerance for comparing errors against the reference.
        time_warn_ratio: timings differing from the reference by more than this
            ratio (in either direction) are reported as warnings, never failures.
        norms: the error norms to check, must be keys of ``results[method]``.

    Returns:
        ``(error_mismatches, timing_warnings)``: human-readable messages for
        every error discrepancy against the shared reference (callers typically
        treat these as failures), and for every timing outside
        ``time_warn_ratio`` of the per-machine reference (informational only).
    """
    machine_info = get_machine_info()
    this_machine_key = machine_key(machine_info)

    methods_entry = {
        method: {
            "nt": nts[method],
            "results": {norm: results[method][norm] for norm in norms},
        }
        for method in methods
    }
    timing_entry = {
        **machine_info,
        "seed": seed,
        "methods": {method: results[method]["time_seconds"] for method in methods},
    }

    reference: dict = {}
    if json_path.exists():
        reference = json.loads(json_path.read_text())

    print("\n" + "=" * 70)
    print(f"Reference file check ({json_path.name}, machine={this_machine_key})")
    print("=" * 70)

    error_mismatches: list[str] = []
    timing_warnings: list[str] = []
    wrote_reference = False

    if "methods" in reference:
        ref_methods = reference["methods"]
        new_methods = [method for method in methods if method not in ref_methods]
        for method in new_methods:
            ref_methods[method] = methods_entry[method]
        if new_methods:
            print(
                f"No shared error reference for: {', '.join(new_methods)}: recording."
            )
            wrote_reference = True

        for method in methods:
            if method in new_methods:
                continue
            ref_res = ref_methods[method]["results"]
            new_res = results[method]
            for norm in norms:
                ref_v, new_v = ref_res[norm], new_res[norm]
                if not np.isclose(new_v, ref_v, rtol=error_rtol, atol=error_atol):
                    error_mismatches.append(
                        f"[{method}] {norm} error changed: "
                        f"reference={ref_v:.6e} -> new={new_v:.6e}"
                    )

        if error_mismatches:
            print("Discrepancies found against the shared error reference:")
            for msg in error_mismatches:
                print(f"  - {msg}")
        else:
            print("Errors match the shared reference.")
    else:
        print("No shared error reference yet: recording one.")
        reference["methods"] = methods_entry
        wrote_reference = True

    timings = reference.setdefault("timings", {})
    if this_machine_key in timings:
        ref_timing = timings[this_machine_key]
        new_timing_methods = [
            method for method in methods if method not in ref_timing["methods"]
        ]
        for method in new_timing_methods:
            ref_timing["methods"][method] = timing_entry["methods"][method]
        if new_timing_methods:
            print(
                f"No timing reference for: {', '.join(new_timing_methods)} "
                f"on machine {this_machine_key}: recording."
            )
            wrote_reference = True

        for method in methods:
            if method in new_timing_methods:
                continue
            ref_t = ref_timing["methods"][method]
            new_t = results[method]["time_seconds"]
            ratio = new_t / max(ref_t, 1e-9)
            if ratio > time_warn_ratio or ratio < 1.0 / time_warn_ratio:
                timing_warnings.append(
                    f"[{method}] time changed: reference={ref_t:.3f}s -> "
                    f"new={new_t:.3f}s (x{ratio:.2f}, tolerance={time_warn_ratio:.2f})"
                )

        if timing_warnings:
            print("Timing warnings:")
            for msg in timing_warnings:
                print(f"  - {msg}")
        else:
            print(f"Timings match the stored reference for {this_machine_key}.")
    else:
        print(f"No timing reference for machine {this_machine_key}: recording one.")
        timings[this_machine_key] = timing_entry
        wrote_reference = True

    if wrote_reference:
        json_path.write_text(json.dumps(reference, indent=2, sort_keys=True) + "\n")
        print(f"Reference written to {json_path}")

    return error_mismatches, timing_warnings
