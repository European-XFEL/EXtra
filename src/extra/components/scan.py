from datetime import timedelta

import numpy as np

from extra_data import DataCollection, SourceData, KeyData, by_id
from .utils import _isinstance_no_import


def _per_motor(value, arg_name, n_motors=2):
    """Expand a parameter for a multi-motor scan into a list of per-motor values."""
    if isinstance(value, (list, tuple)):
        if len(value) != n_motors:
            raise ValueError(f"`{arg_name}` must have {n_motors} values (one per motor), "
                             f"but has {len(value)}")
        return list(value)

    return [value] * n_motors


def _refine_resolution(scan):
    """Estimate the resolution of a motor from the steps detected in a scan.

    This is half the median distance between consecutive steps, ignoring
    consecutive steps that are within the current resolution of each other.
    Returns None if there aren't enough steps to estimate it.
    """
    if len(scan.positions) < 3 or scan._resolution is None:
        return None

    step_diffs = np.abs(np.diff(scan.positions))
    step_diffs = step_diffs[step_diffs > scan._resolution]
    if len(step_diffs) == 0:
        return None

    return np.median(step_diffs) / 2


def _cluster_positions(values, resolution):
    """Merge positions within `resolution` of each other.

    Returns the sorted mean position of each cluster, and the index of the
    cluster for each value.
    """
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return values, np.zeros(0, dtype=int)

    order = np.argsort(values)
    sorted_values = values[order]
    if resolution is None:
        breaks = np.diff(sorted_values) > 0
    else:
        breaks = np.diff(sorted_values) > resolution
    sorted_labels = np.concatenate([[0], np.cumsum(breaks)])

    labels = np.empty_like(sorted_labels)
    labels[order] = sorted_labels
    centres = np.array([sorted_values[sorted_labels == i].mean()
                        for i in range(sorted_labels[-1] + 1)])

    return centres, labels


class Scan:
    """Detect steps in a motor scan.

    Example usage in a Jupyter notebook:

    ```python
            -----------------------------------------------------------
    In [1]: |s = Scan(run["MOTOR/MCMOTORYFACE"])                      |
            |s.info()                                                 |
            -----------------------------------------------------------
    Out[1]: Scan over MOTOR/MCMOTORYFACE.actualPosition from -0.5800 to -0.5600:
             Steps: 21
             Scan time: 0:17:54
             Average step length: 511.33 trains (51.13s)
             Average step size: 1.00e-03 [arb. u.]

            Detection parameters:
             resolution: 5.00e-04
             min_trains: 235

            ----------------------------------------------------------
    In [2]: |s.plot() # Check the detection results                  |
            ----------------------------------------------------------
    ```

    2D scans (e.g. mesh or snake scans over two motors) are supported by
    passing a pair of motors:

    ```python
    s = Scan([run["MOTOR/OUTER"], run["MOTOR/INNER"]])
    s.positions            # (n_steps, 2) array of positions
    s.bin_by_steps(data)   # Averaged data on a (position1, position2) grid
    ```

    If the scan was done with the [scantool][extra.components.Scantool], the
    whole run can be passed and the scanned motor(s) will be found
    automatically:

    ```python
    s = Scan(run)
    ```
    """

    def __init__(self, motor, name=None, resolution=None, min_trains=None, intra_step_filtering=1, *, target=None):
        """The class tries to detect the best parameters automatically, but it will
        still fail in some situations. If that happens either the `resolution`
        or `min_trains` parameters (unlikely to be both) will need to be set
        manually, typically on a per-motor rather than per-run basis.

        Note:
            You should always check the results of the detection with
            [Scan.plot()][extra.components.Scan.plot] to verify that they're
            correct.

        For a 2D scan, pass a list or tuple of two motors as `motor`. Each motor
        is first detected as a 1D scan, and the steps of the 2D scan are the
        (non-empty) intersections of the steps of each motor. The other
        parameters (except `intra_step_filtering`) can then be given as a pair
        of per-motor values, or as a single value used for both motors. The
        motors can also be given as `Scan` objects, in which case they're used
        as-is and the detection parameters for them are ignored.

        If a run (`DataCollection`) is passed as `motor`, the motors are taken
        from the [Scantool][extra.components.Scantool] in the run (see
        [Scantool.scanned_motors][extra.components.Scantool.scanned_motors]),
        using the position properties recorded by the scantool. A
        `mesh`/`dmesh` scan gives a 2D scan, and other scan types a 1D scan
        over the first motor (all the motors move together in those). For
        step scans with a fixed step size the default `resolution` is half
        the [step size][extra.components.Scantool.step_sizes] configured in
        the scantool.

        Args:
            motor (SourceData, KeyData, DataArray, list, DataCollection): An
                object that contains the motor positions and train IDs. If it's a
                `SourceData` object the `actualPosition` key will be used. Note that
                if a [xarray.DataArray][] is passed it *must* have a `trainId`
                coordinate with the train IDs (i.e. obtained with
                [KeyData.xarray()][extra_data.KeyData.xarray]). Raw Numpy arrays are not
                allowed. For a 2D scan this is a list or tuple of two of these
                objects (or of `Scan` objects). If it's a run, the motors scanned by
                the scantool will be used.
            name (str): The name of the motor. Defaults to the source and key
                name. For a 2D scan this can be a pair of names.
            resolution (float): The usable resolution of the motor. Ideally this
                should be slightly above the noise level of the motor (and below the
                step size of the scan). It will be guessed if not passed explicitly.

                This is the trickiest parameter to guess automatically. For
                example, if it's set too high then multiple real steps will be
                detected as single steps. And if it's set too low and there's a
                lot of drift in the motor steps, there can be multiple detected
                steps within a single real step.
            min_trains (int): The minimum number of trains per-step in the
                scan. It will be guessed if not passed explicitly.

                The automatic guessing rarely fails badly. Usually you will only
                need to tweak this if the length of the steps varies a lot and
                some of the smaller steps are being cut out (this often happens
                with energy scans).
            intra_step_filtering (float): A factor that influences how
                aggressively noisy trains within a step will be filtered
                out. Higher values mean less aggressive and lower values mean
                more aggressive.

                This factor is used to remove trains in a step that are outside
                a certain range of the mean value in the step, the main purpose
                being to remove trains on the boundaries of a step. Try tweaking
                this value if there are too many/too few trains being filtered
                around a step.
            target (KeyData, DataArray): Optional target positions of the
                scanned motor. If passed, this will be used to determine steps,
                and trains where the actual motor position (*motor* parameter)
                differs by more than *resolution* are discarded.
        """
        self._subscans = None
        step_resolutions = None
        if isinstance(motor, DataCollection):
            motor, step_resolutions = self._motors_from_scantool(motor)
            if len(motor) == 1:
                motor = motor[0]
                if resolution is None:
                    resolution = step_resolutions[0]

        if isinstance(motor, (list, tuple)):
            self._init_multi(motor, name, resolution, min_trains,
                             intra_step_filtering, target, step_resolutions)
            return

        self._steps = []
        self._resolution = resolution
        self._min_trains = min_trains
        self._intra_step_filtering = intra_step_filtering

        # Debugging variables
        self._diff = None

        self._input_pos, default_name = self._motor_positions(motor)
        self._name = name if name is not None else default_name

        if target is None:
            # Original method: find steps in e.g. motor actualPosition
            steps = self._get_motor_steps(self._input_pos, resolution,
                                          min_trains, intra_step_filtering)

            # Sometimes motors that have jitter are erroneously detected as a
            # single-step scan, so we ignore those and only take scans with more
            # than 1 step detected.
            if len(steps) > 1:
                self._steps = steps
        else:
            # Target positions given: find steps, then filter on target - actual
            if isinstance(target, KeyData):
                target = target.xarray()

            if resolution is None:
                target_diffs = np.diff(target)
                mdn_step = np.median(np.abs(target_diffs[target_diffs != 0]))
                self._resolution = resolution = 0.2 * mdn_step

            # Discard trains where actual is not close to target
            filtered = target[np.absolute(target - self._input_pos) < resolution]

            # Steps defined by changes in target position
            change_ixs = list(np.nonzero(np.diff(filtered))[0] + 1)
            self._steps = [
                (filtered[start].item(), filtered[start:stop].trainId.values)
                for start, stop in zip([0] + change_ixs, change_ixs + [len(filtered)])
            ]

        self._positions = np.array([pos for pos, _ in self.steps])
        self._positions_train_ids = [tids for _, tids in self.steps]

    @staticmethod
    def _motors_from_scantool(run):
        """Find the motors scanned by the scantool in a run.

        Returns a list of the motor positions, and a list of the resolution for
        each motor (or None if the scantool doesn't define one).
        """
        from .scantool import Scantool

        scantool = Scantool(run)
        if not scantool.active:
            raise ValueError(f"The scantool ({scantool.source_name}) was not active in this run, "
                             "please pass the motor(s) to the Scan explicitly")

        scanned_motors = scantool.scanned_motors
        if len(scanned_motors) == 0:
            raise ValueError(f"The scantool ({scantool.source_name}) did a {scantool.scan_type} "
                             "without any motors, please pass the motor(s) to the Scan explicitly")

        positions = scantool.motor_positions()
        motors = [positions[alias] for alias in scanned_motors]

        # Use half a step for the resolution, so that positions snap to the
        # nearest step.
        step_sizes = scantool.step_sizes
        resolutions = [step_sizes[alias] / 2 if alias in step_sizes else None
                       for alias in scanned_motors]

        return motors, resolutions

    @staticmethod
    def _motor_positions(motor):
        """Get the motor positions as a DataArray, and a default name for the motor."""
        from xarray import DataArray

        if isinstance(motor, SourceData):
            return motor["actualPosition"].xarray(), f"{motor.source}.actualPosition"
        elif isinstance(motor, KeyData):
            if not motor.ndim == 1:
                raise ValueError(f"KeyData of motor positions must be 1-dimensional, is actually {motor.ndim}-dimensional")

            return motor.xarray(), f"{motor.source}.{motor.key.removesuffix('.value')}"
        elif isinstance(motor, DataArray):
            if not "trainId" in motor.coords:
                raise ValueError("DataArray of motor positions must have a trainId coordinate")

            return motor, (motor.name if motor.name is not None else "motor")
        else:
            raise TypeError(f"Unrecognized input type: {type(motor)}")

    def _init_multi(self, motors, name, resolution, min_trains,
                    intra_step_filtering, target, step_resolutions=None):
        if len(motors) != 2:
            raise ValueError(f"Only 1D or 2D scans are supported, but {len(motors)} motors were passed")

        names = _per_motor(name, "name")
        resolutions = _per_motor(resolution, "resolution")
        min_trains = _per_motor(min_trains, "min_trains")
        targets = _per_motor(target, "target")

        if step_resolutions is None:
            step_resolutions = [None] * len(motors)

        self._subscans = []
        # Per-motor tolerance for trimming trains from the 2D steps, or None
        trim_tolerances = []
        for m, n, r, mt, t, step_r in zip(motors, names, resolutions, min_trains, targets,
                                          step_resolutions):
            trim_tolerance = None
            if isinstance(m, Scan):
                self._subscans.append(m)
                trim_tolerances.append(trim_tolerance)
                continue
            elif r is not None or t is not None:
                self._subscans.append(Scan(m, name=n, resolution=r, min_trains=mt,
                                           intra_step_filtering=intra_step_filtering, target=t))
                trim_tolerances.append(trim_tolerance)
                continue

            # In 2D scans the motors often move over several trains between
            # steps, or dip briefly while the other motor moves, which makes
            # the guessed resolution much smaller than the step size. So the
            # steps are detected with a coarser resolution of half the step
            # size, either from the scantool or estimated from the steps found
            # with the guessed resolution. The steps found with the coarser
            # resolution can include trains where the motor is still settling,
            # so the trains in the 2D steps are then trimmed to those within
            # the guessed resolution of the step.
            #
            # A motor can also dip in both directions while the other motor
            # moves, so the resolution is guessed with the absolute value of
            # the diffs as weights (see _guess_resolution()).
            positions, _ = self._motor_positions(m)
            fine_resolution = self._guess_resolution(positions, abs_weights=True)

            coarse_resolution = step_r
            if coarse_resolution is None:
                scan = Scan(m, name=n, resolution=fine_resolution, min_trains=mt,
                            intra_step_filtering=intra_step_filtering)
                coarse_resolution = _refine_resolution(scan)
                if coarse_resolution is None or coarse_resolution <= scan._resolution:
                    self._subscans.append(scan)
                    trim_tolerances.append(trim_tolerance)
                    continue

            if fine_resolution is not None and fine_resolution < coarse_resolution:
                trim_tolerance = fine_resolution
            self._subscans.append(Scan(m, name=n, resolution=coarse_resolution, min_trains=mt,
                                       intra_step_filtering=intra_step_filtering))
            trim_tolerances.append(trim_tolerance)
        if any(s.ndim != 1 for s in self._subscans):
            raise ValueError("The motors of a 2D scan must be 1D scans")

        self._name = " and ".join(s.name for s in self._subscans)
        self._resolution = tuple(s._resolution for s in self._subscans)
        self._min_trains = tuple(s._min_trains for s in self._subscans)
        self._intra_step_filtering = intra_step_filtering
        self._input_pos = None
        self._diff = None

        # Steps of the 2D scan are the intersections of the steps of each
        # motor. Small fragments (e.g. from the trains where one motor is
        # moving between steps) are discarded.
        sub_min_trains = [mt for mt in self._min_trains if mt is not None]
        min_step_trains = max(1, min(sub_min_trains) // 2) if sub_min_trains else 1

        def motor_values(scan, tids):
            all_tids = scan._input_pos.trainId.values
            return scan._input_pos.values[np.searchsorted(all_tids, tids)]

        scan1, scan2 = self._subscans
        steps = []
        for pos1, tids1 in scan1.steps:
            for pos2, tids2 in scan2.steps:
                # Skip steps that don't overlap at all
                if tids1[-1] < tids2[0] or tids2[-1] < tids1[0]:
                    continue

                tids = np.intersect1d(tids1, tids2)
                pos = [pos1, pos2]
                for i, (scan, tolerance) in enumerate(zip(self._subscans, trim_tolerances)):
                    if tolerance is None or len(tids) == 0:
                        continue
                    values = motor_values(scan, tids)
                    tids = tids[np.abs(values - pos[i]) <= tolerance]

                if len(tids) < min_step_trains:
                    continue

                # Update the positions of trimmed motors from the remaining trains
                for i, (scan, tolerance) in enumerate(zip(self._subscans, trim_tolerances)):
                    if tolerance is not None:
                        pos[i] = np.mean(motor_values(scan, tids)).item()

                steps.append((tuple(pos), tids))

        steps.sort(key=lambda step: step[1][0])

        # Merge consecutive steps at the same grid position, which can happen if
        # a step of one motor was split in two by the 1D step detection.
        if len(steps) > 0:
            positions = np.array([pos for pos, _ in steps])
            grid_idxs = np.stack([
                _cluster_positions(positions[:, i], res)[1]
                for i, res in enumerate(self._resolution)
            ], axis=-1)

            merged_steps = [steps[0]]
            for i in range(1, len(steps)):
                if (grid_idxs[i] == grid_idxs[i - 1]).all():
                    (prev_pos, prev_tids), (pos, tids) = merged_steps[-1], steps[i]
                    n_prev, n = len(prev_tids), len(tids)
                    merged_pos = tuple((p0 * n_prev + p1 * n) / (n_prev + n)
                                       for p0, p1 in zip(prev_pos, pos))
                    merged_steps[-1] = (merged_pos, np.concatenate([prev_tids, tids]))
                else:
                    merged_steps.append(steps[i])
            steps = merged_steps

        self._steps = steps

        self._positions = np.array([pos for pos, _ in steps]).reshape(-1, 2)
        self._positions_train_ids = [tids for _, tids in steps]

    @classmethod
    def from_motor_targets(cls, motor, *, tolerance=None, name=None):
        """Make a Scan object based on the target positions of a motor

        The steps are defined by the motor target positions. Points are only
        included if the actual position is within *tolerance* of the target.

        For a 2D scan, pass a list or tuple of two motors (`SourceData`
        objects). `tolerance` and `name` can then also be pairs of per-motor
        values.
        """
        if isinstance(motor, (list, tuple)):
            if len(motor) != 2:
                raise ValueError(f"Only 1D or 2D scans are supported, but {len(motor)} motors were passed")

            return cls([
                cls.from_motor_targets(m, tolerance=t, name=n)
                for m, t, n in zip(motor, _per_motor(tolerance, "tolerance"),
                                   _per_motor(name, "name"))
            ])

        target = motor['targetPosition'].xarray()
        actual = motor['actualPosition'].xarray()

        return cls(actual, target=target, name=name, resolution=tolerance)

    @property
    def ndim(self) -> int:
        """Number of motors in the scan (1 for a 1D scan, 2 for a 2D scan)."""
        return 1 if self._subscans is None else len(self._subscans)

    @property
    def name(self) -> str:
        """Name of the device being scanned.

        For a 2D scan this is the names of both motors joined by `and`, see
        [Scan.names][extra.components.Scan.names] for the individual names.
        """
        return self._name

    @property
    def names(self) -> tuple:
        """Tuple with the name of each motor in the scan."""
        if self._subscans is None:
            return (self._name,)
        return tuple(s.name for s in self._subscans)

    @property
    def steps(self) -> list:
        """List of `(position, train_ids)` tuples for each step in the scan.

        For a 2D scan `position` is a tuple of the positions of each motor.
        """
        return self._steps

    @property
    def positions(self) -> np.ndarray:
        """Array of positions for each step.

        For a 2D scan this has shape `(n_steps, 2)`.
        """
        return self._positions

    @property
    def grid_positions(self) -> tuple:
        """Tuple with the sorted, distinct positions of each motor.

        Positions of a motor that are within its resolution of each other are
        merged and averaged, so that e.g. the positions of the inner motor in a
        2D mesh scan are the same for each line of the mesh. These are the
        coordinates used by
        [Scan.bin_by_steps()][extra.components.Scan.bin_by_steps] for 2D scans.
        """
        return self._grid()[0]

    def _grid(self):
        """Return the grid positions of each motor, and an `(n_steps, ndim)`
        array with the index of each step on the grid."""
        positions = self.positions.reshape(len(self.positions), self.ndim)
        resolutions = self._resolution if self.ndim > 1 else (self._resolution,)

        coords, indices = [], []
        for values, resolution in zip(positions.T, resolutions):
            centres, labels = _cluster_positions(values, resolution)
            coords.append(centres)
            indices.append(labels)

        return tuple(coords), np.stack(indices, axis=-1).reshape(len(positions), self.ndim)

    @property
    def positions_train_ids(self) -> list:
        """List of train IDs for each position."""
        return self._positions_train_ids

    def plot(self, figsize=(10, 6), ax=None):
        """Visualize the scan steps.

        Each step is plotted in a different color on top of the motor
        positions. On a long scan with lots of steps you'll probably want to
        zoom in to check the individual steps.

        Example plot:
        ![](../images/scan-plot.png)

        For a 2D scan, each motor is plotted in a separate subplot, with the
        steps of the 2D scan highlighted for both. In that case `ax` must be a
        sequence of two axes, and a list of the two axes is returned.
        """
        import matplotlib.pyplot as plt

        if self.ndim == 1:
            if ax is None:
                fig, ax = plt.subplots(figsize=figsize)

            self._plot_motor_steps(ax, self._input_pos, self.positions, self._resolution)
            ax.set_xlabel("Train ID")
            ax.set_title(f"Scan over {self.name} with {len(self.steps)} steps")
            return ax

        if ax is None:
            fig, ax = plt.subplots(self.ndim, 1, sharex=True, figsize=figsize)
        elif len(ax) != self.ndim:
            raise ValueError(f"`ax` must have {self.ndim} axes for a {self.ndim}D scan")

        for i, (motor_ax, scan) in enumerate(zip(ax, self._subscans)):
            self._plot_motor_steps(motor_ax, scan._input_pos, self.positions[:, i],
                                   scan._resolution)
            motor_ax.set_ylabel(scan.name)

        ax[-1].set_xlabel("Train ID")
        ax[0].set_title(f"{self.ndim}D scan over {self.name} with {len(self.steps)} steps")

        return list(ax)

    def _plot_motor_steps(self, ax, input_pos, positions, resolution):
        """Plot motor positions over trains with the scan steps highlighted."""
        from matplotlib.collections import PatchCollection
        from matplotlib.patches import Rectangle

        # Show all the motor values
        ax.plot(input_pos.trainId, input_pos)

        # Label up to 8 of the steps
        n_steps = len(self._steps)
        label_steps = range(0, n_steps, n_steps // min(n_steps, 8))

        max_tid, min_tid = input_pos.trainId.max(), input_pos.trainId.min()
        mid_train_id = (max_tid + min_tid) / 2

        step_centres_x, step_centres_y = [], []
        rects = []

        for i, (pos, train_ids) in enumerate(zip(positions, self.positions_train_ids)):
            left, right = train_ids.min(), train_ids.max()
            width = right - left
            centre_x = (left + right) / 2
            bottom, top = (pos - resolution), (pos + resolution)
            rects.append(Rectangle((left, bottom), width, top - bottom))
            step_centres_x.append(centre_x)
            step_centres_y.append(pos)

            if i in label_steps:
                if centre_x < mid_train_id:
                    # Left half of plot - label to the right
                    lbl_x = min(right + 2 * width, max_tid)
                    line_x_min = min(right + 0.5 * width, max_tid)
                    line_x_max = min(right + 1.75 * width, max_tid)
                    ha = 'left'
                else:
                    # Right half of plot - label to the left
                    lbl_x = max(left - 2 * width, min_tid)
                    line_x_max = max(left - 0.5 * width, min_tid)
                    line_x_min = max(left - 1.75 * width, min_tid)
                    ha = 'right'

                # clip_on ensures text is not drawn if outside the axis bounds
                # https://discourse.matplotlib.org/t/axes-text-plotting-text-outside-of-axes-bounds/18419/3
                ax.text(lbl_x, pos, str(i), clip_on=True,
                        verticalalignment='center_baseline', horizontalalignment=ha)
                ax.plot([line_x_min, line_x_max], [pos, pos], color='k')

        # Highlight the step position +/- the resolution
        ax.add_collection(
            PatchCollection(rects, facecolor=(1., 0.75, 1.), edgecolor=None)
        )
        ax.scatter(step_centres_x, step_centres_y, marker='x', color='k')

    def bin_by_steps(self, data, uncertainty_method="std"):
        """Average train-resolved data within each scan step.

        This will return a [DataArray][xarray.DataArray] containing the averaged
        value of `data` over each step in the scan, along with `position`,
        `counts`, and `uncertainty` coordinates containing the
        position/counts/uncertainty for each step. The `.name` property will be
        set to `data.name`, and the following attributes will be set:

        - `motor`: `scan.name`
        - `uncertainty_method`: the `uncertainty_method` that was passed,
          indicating either the standard deviation or standard error.

        For a 2D scan the result is on a grid instead, with `position1` and
        `position2` dimensions for the
        [grid positions][extra.components.Scan.grid_positions] of each motor
        (the `long_name` attribute of these coordinates is the motor name).
        The `counts` and `uncertainty` coordinates are 2D as well. All steps
        at the same grid position are averaged together, and grid positions
        that were not visited are NaN with a count of 0.

        Args:
            data (xarray.DataArray): A train-resolved (i.e. with a `trainId`
                coordinate) array to bin.
            uncertainty_method (str): Can be set to `std` to use the standard
                deviation (i.e. the 1-sigma region) or `stderr` to use the
                [standard error](https://en.wikipedia.org/wiki/Standard_error).
        """
        import xarray as xr
        if not isinstance(data, xr.DataArray) or "trainId" not in data.coords:
            raise TypeError("Input must be a DataArray with a `trainId` coordinate")
        elif uncertainty_method != "std" and uncertainty_method != "stderr":
            raise ValueError(f"`uncertainty_method` must be either 'std' or 'stderr', not: {uncertainty_method}")

        if self.ndim > 1:
            return self._bin_by_grid(data, uncertainty_method)

        chunks = self.split_by_steps(data)

        res = xr.concat(
            [c.mean(dim='trainId') for c in chunks],
            dim=xr.Variable("position", self.positions)
        )

        counts = np.array([len(c.coords['trainId']) for c in chunks])
        uncertainty = np.array([c.std().item() for c in chunks])
        if uncertainty_method == "stderr":
            uncertainty /= np.sqrt(counts)

        return res.assign_coords({
            "uncertainty": ("position", uncertainty),
            "counts": ("position", counts),
        }).assign_attrs({
            "motor": self.name,
            "uncertainty_method": uncertainty_method,
        }).rename(data.name)

    def _bin_by_grid(self, data, uncertainty_method):
        """Implementation of bin_by_steps() for 2D scans."""
        import xarray as xr

        grid_coords, grid_idxs = self._grid()
        grid_shape = tuple(len(c) for c in grid_coords)
        dims = ("position1", "position2")

        # Collect the train IDs for each grid position
        cell_tids = {}
        for cell, tids in zip(map(tuple, grid_idxs), self.positions_train_ids):
            cell_tids.setdefault(cell, []).append(tids)

        data_tids = data.coords['trainId']
        chunks = {
            cell: data.sel(trainId=np.intersect1d(np.concatenate(tids), data_tids))
            for cell, tids in cell_tids.items()
        }
        means = {cell: c.mean(dim='trainId') for cell, c in chunks.items()}

        # Fill grid positions that were never visited with NaNs
        empty_cell = xr.full_like(next(iter(means.values())), np.nan, dtype=np.float64)
        res = xr.concat([
            xr.concat([means.get((i, j), empty_cell) for j in range(grid_shape[1])],
                      dim=xr.Variable(dims[1], grid_coords[1]))
            for i in range(grid_shape[0])
        ], dim=xr.Variable(dims[0], grid_coords[0]))

        counts = np.zeros(grid_shape, dtype=int)
        uncertainty = np.full(grid_shape, np.nan)
        for cell, c in chunks.items():
            counts[cell] = len(c.coords['trainId'])
            uncertainty[cell] = c.std().item()
        if uncertainty_method == "stderr":
            # Empty grid positions have NaN uncertainty and 0 counts
            with np.errstate(divide="ignore", invalid="ignore"):
                uncertainty /= np.sqrt(counts)

        res = res.assign_coords({
            "uncertainty": (dims, uncertainty),
            "counts": (dims, counts),
        }).assign_attrs({
            "motor": self.name,
            "uncertainty_method": uncertainty_method,
        }).rename(data.name)

        for dim, name in zip(dims, self.names):
            res[dim].attrs["long_name"] = name

        return res

    def plot_bin_by_steps(self, data, uncertainty_method="std",
                          title=None, xlabel=None, ylabel=None,
                          ax=None, figsize=(9, 5)):
        """Plot step-averaged data.

        This calls [Scan.bin_by_steps()][extra.components.Scan.bin_by_steps] and
        plots the result. Note that while it's possible to explicitly specify
        the title/xlabel/ylabel, it's recommended to set `data.name` and
        `scan.name` and let the plot settings be inferred automatically.

        Example plot with `data.name == "ROI intensity"` and `scan.name ==
        "Theta"`:
        ![](../images/scan-plot-bin-by-steps.png)

        Args:
            data (xarray.DataArray): A train-resolved array to pass to
                [Scan.bin_by_steps()][extra.components.Scan.bin_by_steps].
            uncertainty_method (str): Same as in
                [Scan.bin_by_steps()][extra.components.Scan.bin_by_steps].
            title (str): The title of the plot.
            xlabel (str): The xlabel of the plot.
            ylabel (str): The ylabel of the plot.
            ax (matplotlib.axes.Axes): The axes to plot on. A figure will be
                created if this is not set.
            figsize (tuple): The figure size. Only used if `ax=None`.

        For a 2D scan the binned data is plotted as an image over the grid
        positions of both motors, which is only possible if `data` has no
        dimensions other than the train IDs.
        """
        if self.ndim > 1 and getattr(data, "ndim", 1) > 1:
            raise ValueError("Only 1D data can be plotted for a 2D scan, use "
                             "Scan.bin_by_steps() to bin multidimensional data")

        if ax is None:
            import matplotlib.pyplot as plt
            _, ax = plt.subplots(figsize=figsize)

        binned_data = self.bin_by_steps(data, uncertainty_method=uncertainty_method)

        if self.ndim > 1:
            # The axis labels are taken from the long_name attributes of the
            # position coordinates.
            binned_data.plot(ax=ax)

            if title is None:
                yaxis = binned_data.name if binned_data.name is not None else "Signal"
                title = f"{yaxis} vs {self.name}"
        elif binned_data.ndim == 1:
            uncertainty_label = "standard deviation" if uncertainty_method == "std" else "standard error"
            binned_data.plot.line("-o", markersize=4, label=f"Uncertainty: {uncertainty_label}", ax=ax)
            ax.fill_between(binned_data.position,
                            binned_data - binned_data.uncertainty,
                            binned_data + binned_data.uncertainty,
                            alpha=0.5)
            ax.grid()
            ax.legend()

            if binned_data.name is not None:
                yaxis = binned_data.name
            else:
                ylabel = "Signal [arb. u.]" if ylabel is None else ylabel
                yaxis = "Signal"

            if xlabel is None:
                xlabel = self.name

            if title is None:
                title = f"{yaxis} vs {self.name}"
        else:  # 2D
            binned_data.plot(ax=ax)

            if ylabel is None:
                ylabel = self.name

        if title:
            ax.set_title(title)
        if xlabel:
            ax.set_xlabel(xlabel)
        if ylabel:
            ax.set_ylabel(ylabel)

        return ax

    def split_by_steps(self, data):
        """Split an EXtra or EXtra-data object, or a DataArray, into scan steps.

        This will yield one shorter object of the same type for each step.
        It should work for any object with a ``.select_trains()`` method, and
        for xarray DataArray objects with a 'trainId' coordinate.
        """
        self._check_selectable(data)
        return [self._select_trains(data, tids) for tids in self.positions_train_ids]

    @staticmethod
    def _check_selectable(data):
        if not ((_isinstance_no_import(data, 'xarray', 'DataArray') and "trainId" in data.coords)
                or hasattr(data, 'select_trains')):
            raise TypeError("Input must either have a select_trains method, or "
                            "be a DataArray with a `trainId` coordinate")

    @staticmethod
    def _select_trains(data, tids):
        """Select the trains `tids` from `data` (see `split_by_steps()`)."""
        if _isinstance_no_import(data, 'xarray', 'DataArray') and "trainId" in data.coords:
            return data.sel(trainId=np.intersect1d(tids, data.coords['trainId']))
        else:
            return data.select_trains(by_id[tids])

    def map(self, f, data, parallel=None) -> "xarray.DataArray":
        """Call a function on the data of each scan step in parallel and
        collect the results into an array over the scan positions.

        `f` is called with `data` selected to the trains of each step (see
        [Scan.split_by_steps()][extra.components.Scan.split_by_steps]), and
        must return a number or an array of the same shape for every step.
        The calls are run in parallel processes with
        [pasha](https://github.com/European-XFEL/pasha), so `f` must not
        rely on modifying state in the calling process.

        ```python
        def roi_intensity(run_sel):
            return run_sel["SPB_DET_AGIPD1M-1/DET/0CH0:xtdf", "image.data"].ndarray()[..., 10:20, 10:20].mean()

        intensity = scan.map(roi_intensity, run)
        ```

        For a 1D scan the result has a `position` dimension with one entry
        per step, like [Scan.bin_by_steps()][extra.components.Scan.bin_by_steps].
        For a 2D scan `f` is called once for each
        [grid position][extra.components.Scan.grid_positions] with the
        trains of all the steps at that position, and the result has
        `position1` and `position2` dimensions. Grid positions that were not
        visited are NaN (integer and boolean results are converted to
        floats for this).

        Any dimensions of the values returned by `f` follow the position
        dimensions. If `f` returns a [DataArray][xarray.DataArray], its
        dimension names and coordinates are used (from the first step),
        otherwise they're named `dim_0`, `dim_1`, etc.

        Args:
            f (callable): The function to call on the data of each step.
            data (DataCollection, DataArray): The data to split by steps, e.g. a run or
                anything else that [Scan.split_by_steps()][extra.components.Scan.split_by_steps]
                accepts.
            parallel (int or None): The number of parallel processes to use.
                By default pasha's default is used, and 1 runs everything
                serially in the current process.

        Raises:
            ValueError: If `f` returns values of different shapes for
                different steps.
        """
        import pasha
        import xarray as xr

        self._check_selectable(data)
        if len(self.steps) == 0:
            raise ValueError("The scan has no steps")

        # The trains of each item to call `f` on: steps for a 1D scan, and grid
        # positions for 2D scans.
        if self.ndim == 1:
            item_tids = self.positions_train_ids
        else:
            grid_coords, grid_idxs = self._grid()
            cell_tids = {}
            for cell, tids in zip(map(tuple, grid_idxs), self.positions_train_ids):
                cell_tids.setdefault(cell, []).append(tids)
            cells = list(cell_tids.keys())
            item_tids = [np.sort(np.concatenate(cell_tids[cell])) for cell in cells]

        # Call `f` on the first item here to find out the shape and type of the
        # results, which is needed to allocate the output array.
        first_result = f(self._select_trains(data, item_tids[0]))
        result_shape = np.shape(first_result)
        result_dtype = np.asarray(first_result).dtype
        # Only booleans, integers, floats and complex numbers can go into a
        # shared array.
        if result_dtype.kind not in "biufc":
            raise TypeError("`f` must return a number or an array of numbers, not "
                            f"{type(first_result)} with dtype {result_dtype}")

        if parallel is True:
            parallel = None
        if parallel is not None and int(parallel) < 2:
            psh = pasha.SerialContext()
        else:
            psh = pasha.ProcessContext(parallel)

        results = psh.alloc(shape=(len(item_tids),) + result_shape, dtype=result_dtype)
        results[0] = np.asarray(first_result)

        item_name = "step" if self.ndim == 1 else "grid position"

        def kernel(worker_id, index, item_index):
            result = f(self._select_trains(data, item_tids[item_index]))
            if np.shape(result) != result_shape:
                raise ValueError(f"`f` returned a value of shape {np.shape(result)} for "
                                 f"{item_name} {item_index}, but {result_shape} for "
                                 f"{item_name} 0. It must return values of the same shape "
                                 "for all steps.")
            results[item_index] = np.asarray(result)

        if len(item_tids) > 1:
            psh.map(kernel, list(range(1, len(item_tids))))

        # Names and coordinates of the dimensions of the results
        if isinstance(first_result, xr.DataArray):
            result_dims = first_result.dims
            result_coords = {name: coord for name, coord in first_result.coords.items()
                             if set(coord.dims) <= set(result_dims) and len(coord.dims) > 0}
        else:
            result_dims = tuple(f"dim_{i}" for i in range(len(result_shape)))
            result_coords = {}

        if self.ndim == 1:
            res = xr.DataArray(np.array(results), dims=("position",) + result_dims,
                               coords={"position": self.positions, **result_coords})
        else:
            grid_shape = tuple(len(c) for c in grid_coords)
            dtype = result_dtype
            if len(cells) < np.prod(grid_shape) and not np.issubdtype(dtype, np.inexact):
                dtype = np.float64

            grid = np.full(grid_shape + result_shape, np.nan if np.issubdtype(dtype, np.inexact) else 0,
                           dtype=dtype)
            cell_idxs = np.array(cells)
            grid[cell_idxs[:, 0], cell_idxs[:, 1]] = results

            dims = ("position1", "position2")
            res = xr.DataArray(grid, dims=dims + result_dims,
                               coords={dims[0]: grid_coords[0], dims[1]: grid_coords[1],
                                       **result_coords})
            for dim, name in zip(dims, self.names):
                res[dim].attrs["long_name"] = name

        return res.assign_attrs(motor=self.name).rename(getattr(first_result, "name", None))

    def group_data(self, data):
        """Group data labelled with train IDs by scan step.

        `data` can be an xarray object with trainId coordinates, or a pandas
        object with train IDs in the index. The train IDs can be one level in a
        MultiIndex, so long as the level is named trainId.

        Returns a GroupBy object from the relevant library (e.g. a
        [DataArrayGroupedBy][xarray.core.groupby.DataArrayGroupBy] for a
        [DataArray][xarray.DataArray] input, or a
        [`DataFrameGroupBy`/`SeriesGroupBy`](https://pandas.pydata.org/docs/reference/groupby.html)
        for a [DataFrame][pandas.DataFrame] or [Series][pandas.Series] input).

        For a 2D scan the data is grouped by the
        [grid positions][extra.components.Scan.grid_positions] of both motors.
        For xarray inputs these are added as `position1` and `position2`
        coordinates and used as the group keys, and for pandas inputs the group
        keys are `(position1, position2)` tuples.
        """
        if self.ndim > 1:
            return self._group_data_grid(data)

        train_ix = np.concatenate(self.positions_train_ids)
        scan_pos = np.concatenate([np.full(tids.shape, p) for (p, tids) in self.steps])

        if _isinstance_no_import(data, 'xarray', 'DataArray') \
                or _isinstance_no_import(data, 'xarray', 'Dataset'):
            import xarray as xr
            # Workaround: xarray behaves oddly if the dimension here is also called trainId
            scan_lut = xr.DataArray(
                scan_pos, dims=("trainId_",), coords={'trainId_': train_ix}
            )

            # Discard data for which we don't have a scan step
            dim_w_trains = data.coords['trainId'].dims[0]
            data_sel = data.sel({dim_w_trains: np.isin(data.trainId, scan_lut.trainId_)})
            # Array of scan positions for each entry in data
            scan_pos_per_train = scan_lut.sel(trainId_=data_sel.trainId)

            return data_sel.groupby(scan_pos_per_train)
        else:
            # For now, assume anything not xarray is pandas. This *might* work
            # for other dataframe libraries too.
            import pandas as pd
            scan_lut = pd.Series(scan_pos, index=train_ix)

            # Discard data for which we don't have a scan step
            tids = data.index
            if isinstance(tids, pd.MultiIndex):
                tids = tids.get_level_values('trainId')
            data_sel = data[tids.isin(train_ix)]

            tids_sel = data_sel.index
            if isinstance(tids_sel, pd.MultiIndex):
                tids_sel = tids_sel.get_level_values('trainId')
            # Array of scan positions for each entry in data
            scan_pos_per_train = scan_lut[tids_sel]

            return data_sel.groupby(scan_pos_per_train.values)

    def _group_data_grid(self, data):
        """Implementation of group_data() for 2D scans."""
        import pandas as pd

        grid_coords, grid_idxs = self._grid()
        # Grid position of each motor for each step, shape (n_steps, ndim)
        step_grid_pos = np.stack([c[idx] for c, idx in zip(grid_coords, grid_idxs.T)], axis=-1)

        train_ix = np.concatenate(self.positions_train_ids)
        scan_pos = np.concatenate([
            np.repeat(pos[np.newaxis], len(tids), axis=0)
            for pos, tids in zip(step_grid_pos, self.positions_train_ids)
        ])
        train_lut = pd.Index(train_ix)
        dims = ("position1", "position2")

        if _isinstance_no_import(data, 'xarray', 'DataArray') \
                or _isinstance_no_import(data, 'xarray', 'Dataset'):
            # Discard data for which we don't have a scan step
            dim_w_trains = data.coords['trainId'].dims[0]
            data_sel = data.sel({dim_w_trains: np.isin(data.trainId, train_ix)})

            rows = train_lut.get_indexer(data_sel.trainId.values)
            data_sel = data_sel.assign_coords({
                dim: (dim_w_trains, scan_pos[rows, i]) for i, dim in enumerate(dims)
            })

            return data_sel.groupby(list(dims))
        else:
            # Discard data for which we don't have a scan step
            tids = data.index
            if isinstance(tids, pd.MultiIndex):
                tids = tids.get_level_values('trainId')
            data_sel = data[tids.isin(train_ix)]

            tids_sel = data_sel.index
            if isinstance(tids_sel, pd.MultiIndex):
                tids_sel = tids_sel.get_level_values('trainId')

            rows = train_lut.get_indexer(tids_sel)
            return data_sel.groupby([scan_pos[rows, i] for i in range(len(dims))])

    def _plot_resolution_data(self):
        """Plot the data points that used to guess the resolution.

        This is an internal function meant to help with debugging.
        """
        if self.ndim > 1:
            return [scan._plot_resolution_data() for scan in self._subscans]

        if len(self.steps) == 0 or self._diff is None:
            print("No data, automatic resolution detection was not used.")
            return

        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 5))

        diff_filt_masked = self._diff.copy()
        diff_filt_masked[~self._filter_positions_mask(self._diff)] = 0

        plt.plot(self._diff, "*", label="Full diff points")
        plt.plot(diff_filt_masked, "*", label="Filtered points")
        plt.axhline(self._diff_lb, c="k")
        plt.axhline(self._diff_ub, c="k")
        plt.legend()

        return ax

    @classmethod
    def _mkscan(cls, n_steps, step_size=10, step_length=10, step_length_rnd=0):
        """Create a mock scan with specific parameters.

        This is an internal function to help with debugging and testing.
        """
        # Helper lambda to calculate an offset to add to the step length to
        # randomize it, such that the step length is between 0x-2x step_length.
        length_offset = lambda: int(step_length_rnd * np.random.uniform(-step_length, step_length))
        steps = [np.full(max(1, step_length + length_offset()),
                         i * step_size)
                 for i in range(n_steps)]

        motor = np.concatenate(steps, dtype=np.float64)

        from xarray import DataArray
        motor = DataArray(motor,
                          name="fake-motor",
                          dims=("trainId",),
                          coords={
                              "trainId": np.arange(len(motor))
                          })

        return cls(motor), steps

    def _filter_positions_mask(self, positions):
        return (self._diff_lb <= positions) & (positions <= self._diff_ub)

    def _guess_resolution(self, position, abs_weights=False):
        # When guessing the resolution we only take the middle 50% of trains to
        # try to cut out any backlash around the ends.
        cutoff_trains = int(len(position) * 0.25)
        self._position_subset = position[cutoff_trains:len(position) - cutoff_trains]

        self._diff = np.diff(self._position_subset)
        self._diff = self._diff[self._diff != 0]

        # If there is no non-zero diffs the motor definitely isn't moving at all
        if len(self._diff) == 0:
            return None

        # Filter the deltas by two standard deviations. This is
        # partly to remove any backlash from the motor moving into
        # the start position, partly to try to remove any movements
        # smaller than the step size.
        diff_std = np.nanstd(self._diff)
        diff_mean = np.nanmean(self._diff)
        self._diff_lb = diff_mean - diff_std * 2
        self._diff_ub = diff_mean + diff_std * 2
        diff_filt = self._diff[self._filter_positions_mask(self._diff)]

        # If everything has been filtered out then the motor probably isn't
        # moving at all.
        if len(diff_filt) == 0:
            return None

        # If all the diff's sum to 0 then taking the weighted average will fail
        # later with a ZeroDivisionError. This only happens in very specific
        # situations where the motor value is jittering between two values such
        # that the diffs have a constant magnitude `C`and jump between +C and
        # -C. And if there are equal counts of +C and -C then the total sum will
        # be 0.
        if not abs_weights and np.sum(diff_filt) == 0:
            return None

        # Take the average of the diffs, weighted by their value
        # to try to ignore jitter or drift within the steps, which
        # will show up as lots of little diffs.
        #
        # With signed weights, positive and negative diffs (e.g. from a motor
        # that dips briefly while another motor moves in a 2D scan) cancel out
        # in the sum of weights, giving a wildly wrong estimate. That's what
        # `abs_weights` is for. It isn't the default for 1D scans because the
        # signed weights are also what makes a motor that's only jittering
        # come out as not being scanned.
        if abs_weights:
            diff_filt = np.abs(diff_filt)
        est_step_size = np.average(diff_filt, weights=diff_filt)

        # Rule of thumb that seems to work: use a resolution of half the
        # estimated step size.
        return np.abs(est_step_size) / 2

    def _guess_min_trains(self, steps):
        step_lengths = np.array([len(tids) for _, tids in steps
                                if len(tids) > 1])
        mean_step_length = np.nanmean(step_lengths)

        # Rule of thumb that seems to work: set min_trains to roughly half the
        # mean step size (absolute minimum is 2 trains).
        return int(max(2, mean_step_length // 2))

    def _get_motor_steps(self, actual_pos, resolution, min_trains, intra_step_filtering):
        if resolution is None:
            resolution = self._guess_resolution(actual_pos)

            # If the motor isn't moving at all then _guess_resolution() will
            # fail and return None.
            if resolution is None:
                return []

        self._resolution = resolution

        # Initialize the positions
        steps = [ (actual_pos[0].item(), [actual_pos.trainId[0].item()]) ]

        for x in actual_pos[1:]:
            # Assume that the current step is the last position added
            current_step = steps[-1][0]

            if current_step - resolution < x < current_step + resolution:
                # If we're within bounds of the current step, add the train ID
                steps[-1][1].append(x.trainId.item())
            else:
                # Otherwise create a new step.
                new_step = x.item()
                steps.append((new_step, [x.trainId.item()]))

        if min_trains is None:
            min_trains = self._guess_min_trains(steps)
        self._min_trains = min_trains

        # Final filtering
        step_idxs_to_delete = []
        for i in range(len(steps)):
            _, tids = steps[i]

            # Remove trains that are outside `intra_step_filtering` standard
            # deviations of the mean position of the step.
            step_positions = actual_pos.sel(trainId=tids)
            std = np.std(step_positions).item() * intra_step_filtering
            mean = np.nanmean(step_positions).item()

            for tid in tids.copy():
                step_pos = step_positions.sel(trainId=tid).item()
                if not (mean - std <= step_pos <= mean + std):
                    tids.remove(tid)

            # Remove all positions with too few trains
            if len(tids) < min_trains:
                step_idxs_to_delete.append(i)

        # Delete from list in reverse order so that we don't invalidate any
        # indices in the process.
        for i in sorted(step_idxs_to_delete, reverse=True):
            del steps[i]

        # Ensure that the range of trains selected for each step is
        # contiguous. We assume that there's no need to remove trains from the
        # middle of a step.
        all_tids = actual_pos.trainId.data
        for i in range(len(steps)):
            step_tids = steps[i][1]
            start_tid_idx = np.argwhere(all_tids == step_tids[0])[0][0]
            end_tid_idx = np.argwhere(all_tids == step_tids[-1])[0][0]

            # Note that we add 1 to end_tid_idx so that the end train ID will be
            # included too, otherwise it'd be skipped as the stop value of a
            # range.
            final_tids = all_tids[start_tid_idx:end_tid_idx + 1]

            # Go over the positions and set them to the mean value of the motor for
            # their train IDs. Right now they're set to the value of the first train
            # in the step, which can be subtly off from what a user would expect.
            final_position = actual_pos.sel(trainId=final_tids).mean().item()

            steps[i] = (final_position, final_tids)

        # Detect backlash at the beginning by comparing the step direction of
        # the first and second steps. If there's backlash they're typically not
        # the same, so we remove the first step if so.
        # Consecutive steps at the same position (e.g. if the motor dips
        # briefly in the middle of a step) are ignored for this.
        distinct_positions = [step[0] for step in steps[:1]]
        for pos, _ in steps[1:]:
            if len(distinct_positions) == 3:
                break
            if abs(pos - distinct_positions[-1]) > resolution:
                distinct_positions.append(pos)

        if len(distinct_positions) >= 3:
            first_step = distinct_positions[1] - distinct_positions[0]
            second_step = distinct_positions[2] - distinct_positions[1]
            if np.sign(first_step) != np.sign(second_step):
                del steps[0]

        return steps

    def __repr__(self):
        return f"<{self.format(compact=True)}>"

    def info(self, compact=False):
        """Print information about the scan from [Scan.format()][extra.components.Scan.format]"""
        print(self.format(compact=compact))

    def format(self, compact=False) -> str:
        """Format information about the scan as a string.

        Args:
            compact (bool): Whether to format the information in a one-line or
                multi-line string.
        """
        if compact:
            return f"Scan over {self.name} with {len(self.steps)} steps"

        if len(self.steps) == 0:
            return f"No steps detected for {self.name}"

        if self.ndim > 1:
            return self._format_grid()

        start_pos = self.positions[0]
        end_pos = self.positions[-1]
        n_steps = len(self.positions)
        avg_step_length = np.nanmean([len(tids) for tids in self.positions_train_ids])
        avg_step_time = avg_step_length / 10
        avg_step_size = np.nanmean(np.diff(self.positions))

        start_train = self.positions_train_ids[0][0]
        end_train = self.positions_train_ids[-1][-1]
        scan_time = timedelta(seconds=round((end_train - start_train) / 10))

        return f"Scan over {self.name} from {start_pos:.4f} to {end_pos:.4f}:\n" \
               f" Steps: {n_steps}\n" \
               f" Scan time: {scan_time}\n" \
               f" Average step length: {avg_step_length:.2f} trains ({avg_step_time:.2f}s)\n" \
               f" Average step size: {avg_step_size:.2e} [arb. u.]\n" \
               "\n" \
               f"Detection parameters:\n" \
               f" resolution: {self._resolution:.2e}\n" \
               f" min_trains: {self._min_trains}\n" \
               f" intra_step_filtering: {self._intra_step_filtering}"

    def _format_grid(self):
        """Implementation of format() for 2D scans."""
        grid_coords, grid_idxs = self._grid()
        n_steps = len(self.positions)
        grid_shape = " x ".join(str(len(c)) for c in grid_coords)
        n_visited = len({tuple(idx) for idx in grid_idxs})

        avg_step_length = np.nanmean([len(tids) for tids in self.positions_train_ids])
        avg_step_time = avg_step_length / 10

        start_train = self.positions_train_ids[0][0]
        end_train = self.positions_train_ids[-1][-1]
        scan_time = timedelta(seconds=round((end_train - start_train) / 10))

        def fmt_param(value):
            return "None" if value is None else f"{value:.2e}"

        lines = [
            f"{self.ndim}D scan over {self.name}:",
            f" Steps: {n_steps}",
            f" Grid: {grid_shape} ({n_visited} positions visited)",
            f" Scan time: {scan_time}",
            f" Average step length: {avg_step_length:.2f} trains ({avg_step_time:.2f}s)",
        ]
        for name, coords in zip(self.names, grid_coords):
            avg_step_size = np.nanmean(np.diff(coords)) if len(coords) > 1 else np.nan
            lines.append(f" {name}: {len(coords)} positions from {coords[0]:.4f} to "
                         f"{coords[-1]:.4f}, average step size {avg_step_size:.2e} [arb. u.]")

        lines += [
            "",
            "Detection parameters:",
            " resolution: " + ", ".join(fmt_param(r) for r in self._resolution),
            " min_trains: " + ", ".join(str(mt) for mt in self._min_trains),
            f" intra_step_filtering: {self._intra_step_filtering}",
        ]

        return "\n".join(lines)
