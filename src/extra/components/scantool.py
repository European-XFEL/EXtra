import ast
from warnings import warn

import numpy as np
from extra_data import SourceData

from .utils import _isinstance_no_import


class Scantool:
    """Interface for the European XFEL scantool (Karabacon).

    ```python
            -----------------------------------------------------------
    In [1]: |scantool = Scantool(run)                                 |
            |scantool.info()                                          |
            -----------------------------------------------------------
    Out[1]: Scantool (MID_RR_SYS/MDL/KARABACON) configuration:
              Scan type: dscan
              Acquisition time: 1.0s

            Motors:
              DET2_TX (MID_EXP_DES/MOTOR/DET2_TX): -0.05 -> 0.05, 100 steps
    ```

    See the [scantool
    documentation](https://rtd.xfel.eu/docs/scantool/en/latest/index.html) for
    more information about the device itself.
    """

    def __init__(self, run, src=None):
        """
        Args:
            run (extra_data.DataCollection): A run containing the scantool.
            src (str): The device name of the scantool. If this is not passed the class
                will try to find the right device automatically.
        """
        if src is None:
            possible_devices = [x for x in run.control_sources if "KARABACON" in x]
            if len(possible_devices) == 0:
                raise RuntimeError("Could not find a KARABACON device in the run, please pass an explicit source name with the `src` argument'")
            elif len(possible_devices) == 1:
                src = possible_devices[0]
            else:
                raise RuntimeError(f"Found multiple possible scantools, please pass one explicitly with the `src` argument: {', '.join(possible_devices)}")

        values = run.get_run_values(src)

        def get_first_value(keys):
            for key in keys:
                if key in values:
                    return values[key]

            raise KeyError(f"Could not find any of these RUN section keys: {', '.join(keys)}")

        # These are a list of possible property names for different versions of
        # the scantool. So far we've only seen the names being different, the
        # values are the same.
        acquisition_time_keys = ["deviceEnv.acquisitionTime.value", "acquisitionTime.value",
                                 "deviceEnv.acquisitionTimes.value"]
        active_motors_keys = ["deviceEnv.activeMotors.value", "activeMotors.value"]

        # Get scan metadata and list of motors
        self._run = run
        self._source_name = src
        self._source = run[src]
        self._active = self.source["isMoving"].ndarray().any()
        self._scan_type = values["scanEnv.scanType.value"]
        self._motors = [x.decode() for x in get_first_value(active_motors_keys) if len(x) > 0]

        # Newer versions store a vector with the acquisition time of each step
        # (padded with the last element for missing steps). For cscan/tscan
        # only the first element is used, as the duration of the whole scan:
        # - https://git.xfel.eu/karaboDevices3/Karabacon/-/blob/f015ea57e2d613f5dfdd2d34355a8f5ffaa10ef5/src/karabacon/Karabacon.py#L636
        # - https://git.xfel.eu/karaboDevices3/Karabacon/-/blob/f015ea57e2d613f5dfdd2d34355a8f5ffaa10ef5/src/karabacon/Karabacon.py#L972
        # - https://git.xfel.eu/karaboDevices3/Karabacon/-/blob/f015ea57e2d613f5dfdd2d34355a8f5ffaa10ef5/src/karabacon/Karabacon.py#L1070
        self._acquisition_time = get_first_value(acquisition_time_keys)
        if _isinstance_no_import(self._acquisition_time, "numpy", "ndarray"):
            acq_times = self._acquisition_time
            if self._scan_type in ("cscan", "tscan") or (acq_times == acq_times[0]).all():
                self._acquisition_time = acq_times[0]

        def decode_strings(strings):
            # Vectors of strings in the RUN section can be padded with empty
            # strings, like the active motors.
            strings = [x.decode() if isinstance(x, bytes) else x for x in strings]
            return [x for x in strings if len(x) > 0]

        # Newer versions store the device names and the properties holding
        # the positions of the active motors directly.
        self._motor_position_keys = None
        if "deviceEnv.activeMotorPositionKeys.value" in values:
            position_keys = decode_strings(values["deviceEnv.activeMotorPositionKeys.value"])
            if len(position_keys) == len(self._motors):
                self._motor_position_keys = dict(zip(self._motors, position_keys))

        # The deviceEnv.activeMotors property stores the motor aliases,
        # but we can try to get the actual device names from the
        # actualConfiguration property.
        self._motor_devices = None
        motors_line = [x for x in values["actualConfiguration.value"].split("---") if "Motors:" in x]
        device_names_warning = "Couldn't extract the Karabo device names for the active motors."
        device_ids = decode_strings(values.get("deviceEnv.activeMotorDeviceIds.value", []))
        if len(device_ids) == len(self._motors) and len(device_ids) > 0:
            self._motor_devices = dict(zip(self._motors, device_ids))
        elif len(motors_line) == 1:
            try:
                motors_list = motors_line[0].strip().removeprefix("Motors: ")
                motors_list = [x.split(":")[0] for x in ast.literal_eval(motors_list)]
                self._motor_devices = dict(zip(self._motors, motors_list))
            except Exception:
                warn(device_names_warning)
        else:
            warn(device_names_warning)

        # Get the number of steps and start/stop positions for each motor
        n_motors = len(self.motors)
        self._steps = dict(zip(self.motors,
                               values["scanEnv.steps.value"][:n_motors]))
        self._start_positions = dict(zip(self.motors,
                                         values["scanEnv.startPoints.value"][:n_motors]))
        self._stop_positions = dict(zip(self.motors,
                                        values["scanEnv.stopPoints.value"][:n_motors]))

        # The step size of each motor in step scans. For 1D step scans the
        # number of steps is shared between the motors, and for mesh scans
        # each of the two motors has its own. If there are fewer start/stop
        # points than motors the last one applies to the remaining motors.
        starts = np.atleast_1d(values["scanEnv.startPoints.value"])
        stops = np.atleast_1d(values["scanEnv.stopPoints.value"])
        steps = np.atleast_1d(values["scanEnv.steps.value"])
        self._step_sizes = {}
        if self._scan_type in ("ascan", "dscan", "mesh", "dmesh"):
            is_mesh = self._scan_type in ("mesh", "dmesh")
            for i, alias in enumerate(self.motors[:2] if is_mesh else self.motors):
                n_steps = steps[min(i, len(steps) - 1)] if is_mesh else steps[0]
                distance = abs(stops[min(i, len(stops) - 1)] - starts[min(i, len(starts) - 1)])
                step_size = float(distance / max(n_steps, 1))
                if step_size > 0:
                    self._step_sizes[alias] = step_size

    @property
    def source_name(self) -> str:
        """The name of the scantool device."""
        return self._source_name

    @property
    def source(self) -> SourceData:
        """`SourceData` object for the device."""
        return self._source

    @property
    def active(self) -> bool:
        """Boolean to indicate whether the scantool was used during the run."""
        return self._active

    @property
    def scan_type(self) -> str:
        """The type of scan configured (ascan, dscan, mesh, etc)."""
        return self._scan_type

    @property
    def acquisition_time(self):
        """Acquisition time in seconds.

        Usually a single number, unless the acquisition time was set per-step in
        which case it will be an array.
        """
        return self._acquisition_time

    @property
    def motors(self) -> list:
        """List of aliases of the motors being moved.

        Note that these are scantool-specific aliases, not [EXtra-data
        aliases](https://extra-data.readthedocs.io/en/latest/reading_files.html#using-aliases).
        """
        return self._motors

    @property
    def motor_devices(self) -> dict:
        """A dictionary mapping motor aliases to their actual device names.

        Warning:
            This property is obtained by parsing a configuration string, which may
            not be compatible with previous versions of the scantool. If it was not
            possible to get the device names then a warning will be printed when
            initializing the class, and this property will be ``None``.
        """
        return self._motor_devices

    @property
    def motor_position_keys(self) -> dict:
        """A dictionary mapping motor aliases to the property of their device
        that holds the motor position (e.g. `actualPosition`).

        This is only available for newer versions of the scantool, for older
        versions this property is `None`.
        """
        return self._motor_position_keys

    @property
    def scanned_motors(self) -> list:
        """List of aliases of the motors that define the steps of the scan.

        For a 2D (`mesh`/`dmesh`) scan these are the first two motors, with the
        outer (slow) motor first. For a time scan (`tscan`) there are no
        scanned motors. For other scans all the motors move together, so the
        first motor is enough to define the steps.
        """
        if self.scan_type == "tscan":
            return []
        elif self.scan_type in ("mesh", "dmesh"):
            return self.motors[:2]
        else:
            return self.motors[:1]

    def motor_positions(self, run=None) -> dict:
        """Get the positions of the motors being moved.

        Args:
            run (extra_data.DataCollection): The run to get the motor positions
                from. Defaults to the run the `Scantool` was created from.

        Returns:
            A dictionary mapping the motor aliases to
            [KeyData][extra_data.KeyData] objects for their positions.
        """
        missing = []
        if self.motor_devices is None:
            missing.append("deviceEnv.activeMotorDeviceIds")
        if self.motor_position_keys is None:
            missing.append("deviceEnv.activeMotorPositionKeys")
        if len(missing) > 0:
            raise RuntimeError(f"Couldn't get the device names or position keys of the motors "
                               f"{self.motors} from the scantool, {' and '.join(missing)} must "
                               "have one entry per active motor (they're only saved by newer "
                               "versions of the scantool)")

        run = self._run if run is None else run
        positions = {}
        for alias in self.motors:
            device, key = self.motor_devices[alias], self.motor_position_keys[alias]
            if device not in run.control_sources:
                raise RuntimeError(f"Motor {alias} ({device}) is not in the run")
            positions[alias] = run[device, key]

        return positions

    @property
    def steps(self) -> dict:
        """A dictionary mapping motor aliases to the number of steps they were
        scanned over."""
        return self._steps

    @property
    def step_sizes(self) -> dict:
        """A dictionary mapping motor aliases to the size of their steps.

        This is only defined for step scans with a fixed step size (`ascan`,
        `dscan`, `mesh` and `dmesh`), for other scan types it's empty.
        """
        return self._step_sizes

    @property
    def start_positions(self) -> dict:
        """A dictionary mapping motor aliases to their start positions."""
        return self._start_positions

    @property
    def stop_positions(self) -> dict:
        """A dictionary mapping motor aliases to their stop positions."""
        return self._stop_positions

    def _motor_fmt(self, name, compact=True):
        """Helper function to format a single motor"""
        motion_info = f"{self.start_positions[name]} -> {self.stop_positions[name]}, {self.steps[name]} steps"

        if compact:
            return f"{name} ({motion_info})"
        elif not compact:
            if self.motor_devices is None:
                return f"{name}: {motion_info}"
            else:
                return f"{name} ({self.motor_devices[name]}): {motion_info}"

    def info(self, compact=False):
        """Print information about the scantool from [Scantool.format()][extra.components.Scantool.format]."""
        print(self.format(compact=compact))

    def format(self, compact=False):
        """Format information about the scantool as a string.

        Args:
            compact (bool): Whether to print the information in a compact 1-line format or a
                multi-line format.
        """
        if compact and not self.active:
            return f"Scantool ({self.source_name}) not active."
        else:
            if compact:
                motor_info = [self._motor_fmt(name, compact=True) for name in self.motors]
                return f"{self.scan_type} {self.acquisition_time}s: {', '.join(motor_info)}"
            else:
                info = [f"Scantool ({self.source_name}) configuration:",
                        f"  Scan type: {self.scan_type}",
                        f"  Acquisition time: {self.acquisition_time}s",
                        "",
                        "Motors:"]

                info.extend(["  " + self._motor_fmt(name, compact=False)
                             for name in self.motors])

                if not self.active:
                    info = ["Note: the scantool was not active for this run!",
                            ""] + info

                return "\n".join(info)

    def __repr__(self):
        if len(self.motors) == 1:
            motor_str = self.motors[0]
        else:
            motor_str = f"{len(self.motors)} motors"

        active_str = "" if self.active else " (inactive)"
        return f"<Scantool {self.source_name}{active_str} configured for {self.scan_type} over {motor_str}>"
