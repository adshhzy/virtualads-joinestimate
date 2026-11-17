"""Two-point sparse differences using the existing observation dependencies."""
from time import perf_counter

import numpy as np
from scipy.optimize._numdiff import approx_derivative, group_columns

from .. import utils
from .problem import marking_layout


class _Group:
    """A fixed set of observation rows for one group of independent columns."""

    def __init__(self, problem, active, scale, batches):
        self.kwargs = kw = problem.kwargs.copy()
        self.global_sources = []
        self.rows = np.flatnonzero(active)
        # Indices in the reduced evaluation, in loss_func_offline's row order.
        computed_rows = []
        cursor = 0
        gb = kw['gb_matching_dict']
        subset = gb.copy()
        kw['gb_matching_dict'] = subset
        selected = []
        for frame, world in enumerate(gb['pts3d']):
            end = cursor + 2 * len(world)
            indices = np.flatnonzero(active[cursor:end].reshape(-1, 2).any(axis=1))
            if len(indices) == 1 and len(world) > 1:
                # Retain the matrix-matrix kernel of the full-frame projection.
                indices = np.repeat(indices, 2)
            computed_rows.extend((cursor + 2 * indices[:, None] + [0, 1]).ravel())
            if len(indices) == 0:
                selection = slice(0, 0)
            elif np.array_equal(indices, np.arange(len(world))):
                selection = slice(None)
            else:
                selection = indices
                # Fancy indexing copies the world points. Refresh after every L/W update.
                self.global_sources.append((frame, world, indices))
            selected.append(selection)
            cursor = end
        for key in ('pts3d', 'pts2d', 'kpidx', 'observation_weights', 'image_normals'):
            if gb.get(key) is not None:
                subset[key] = [values[selection] for values, selection in zip(gb[key], selected, strict=True)]

        graph = {}
        for edge, pair in (kw['loc_matching_dict'] or {}).items():
            end = cursor + 4 * len(pair[0])
            if active[cursor:end].any():
                graph[edge] = pair
                computed_rows.extend(range(cursor, end))
            cursor = end
        kw['loc_matching_dict'] = graph
        keys = tuple(graph)
        if keys not in batches:
            # Keep the full problem's legacy per-edge arithmetic even when a
            # homogeneous subset of a mixed-precision graph could be batched.
            batches[keys] = utils.prepare_sift_batch(graph) if problem.sift_batch is not None else None
        kw['sift_batch'] = batches[keys]
        self.edge_count = len(keys)

        marks = []
        for originals in kw.get('paired_lines_lst') or ():
            frame_marks = {}
            for name, marking in originals.items():
                points = marking.get('2d_pts')
                _, geometry, components = marking_layout(name)
                if points is None or marking.get(geometry) is None:
                    continue
                end = cursor + components * len(points)
                if active[cursor:end].any():
                    frame_marks[name] = marking
                    computed_rows.extend(range(cursor, end))
                cursor = end
            marks.append(frame_marks)
        kw['paired_lines_lst'] = marks if any(marks) else None
        # The existing loss appends its small regularization block as a whole.
        computed_rows.extend(range(cursor, len(active)))
        computed_rows = np.asarray(computed_rows, dtype=np.intp)
        # Duplicate singleton rows carry the same value.
        lookup = np.full(len(active), -1, dtype=np.intp)
        lookup[computed_rows] = np.arange(len(computed_rows))
        selection = lookup[self.rows]
        if np.any(selection < 0):
            raise ValueError('Selected observations do not cover the sparsity pattern.')
        self.selection = selection
        self.scale = scale[self.rows]

    def evaluate(self, params, base):
        result = base.copy()
        if len(self.rows):
            for frame, source, indices in self.global_sources:
                self.kwargs['gb_matching_dict']['pts3d'][frame] = source[indices]
            value = utils.loss_func_offline(params, **self.kwargs)
            result[self.rows] = value[self.selection] * self.scale
        return result


class PartialNumericJacobian:
    """Maintain one full weighted base residual; update dependent rows per perturbation."""

    def __init__(self, problem, pattern, scale, bounds, unpack):
        start = perf_counter()
        self.problem = problem
        self.pattern = pattern
        self.scale = scale
        self.bounds = bounds
        self.unpack = unpack
        self.groups = group_columns(pattern)
        batches = {tuple(problem.kwargs['loc_matching_dict'] or {}): problem.sift_batch}
        self.plans = []
        for group in range(1 + max(self.groups)):
            active = np.asarray(pattern[:, self.groups == group].sum(axis=1)).ravel() != 0
            self.plans.append(_Group(problem, active, scale, batches))
        self.base_x = None
        self.base_residual = None
        self.calls = 0
        self.partial_evaluations = 0
        self.elapsed_seconds = 0.
        self.setup_seconds = perf_counter() - start

    def objective(self, x):
        residual = self.problem.residual(self.unpack(x)) * self.scale
        self.base_x = x.copy()
        self.base_residual = residual.copy()
        return residual

    def __call__(self, x):
        start = perf_counter()
        if not np.array_equal(self.base_x, x):
            self.objective(x)
        base = self.base_residual

        def perturb(trial):
            changed = np.flatnonzero(trial != x)
            if not len(changed):
                return base
            group = self.groups[changed[0]]
            if not np.all(self.groups[changed] == group):
                raise ValueError('The numerical perturbation crossed sparsity groups.')
            self.partial_evaluations += 1
            return self.plans[group].evaluate(self.unpack(trial), base)

        try:
            jac = approx_derivative(perturb, x, method='2-point', f0=base,
                                    bounds=self.bounds, sparsity=(self.pattern, self.groups))
        finally:
            self.unpack(x)  # Restore shared geometry even if computing a column fails.
        self.calls += 1
        self.elapsed_seconds += perf_counter() - start
        return jac

    def statistics(self):
        return dict(setup_seconds=self.setup_seconds, evaluate_seconds=self.elapsed_seconds,
                    jacobian_calls=self.calls, partial_evaluations=self.partial_evaluations,
                    full_residual_calls=self.problem.calls, groups=len(self.plans),
                    sift_edges_per_jacobian=sum(plan.edge_count for plan in self.plans),
                    full_sift_edges_per_jacobian=len(self.plans) * len(self.problem.kwargs['loc_matching_dict'] or {}))
