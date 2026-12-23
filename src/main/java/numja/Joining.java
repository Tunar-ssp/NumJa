package numja;

import java.util.Arrays;
import numja.exceptions.InvalidShapeException;

// Putting arrays together, cutting them apart, and sorting.
final class Joining {
    private Joining() {}

    static ndarray concatenate(ndarray[] arrays, int axis) {
        if (arrays.length == 0) throw new InvalidShapeException("need at least one array to concatenate");
        ndarray first = arrays[0];
        if (first.ndim() == 0) throw new InvalidShapeException("zero-dimensional arrays cannot be concatenated");
        axis = Shapes.axis(axis, first.ndim());

        int total = 0;
        DType type = first.dtype();
        for (ndarray a : arrays) {
            boolean fits = a.ndim() == first.ndim();
            for (int i = 0; i < first.ndim() && fits; i++) {
                fits = i == axis || a.shape[i] == first.shape[i];
            }
            if (!fits) {
                throw new InvalidShapeException("concatenate(): shapes " + Shapes.format(first.shape) + " and "
                    + Shapes.format(a.shape) + " must match except along axis " + axis);
            }
            total += a.shape[axis];
            type = DType.promote(type, a.dtype());
        }

        int[] shape = first.shape();
        shape[axis] = total;
        ndarray out = new ndarray(type, shape);
        int start = 0;
        for (ndarray a : arrays) {
            out.range(axis, start, a.shape[axis], 1).assign(a);
            start += a.shape[axis];
        }
        return out;
    }

    // Like concatenate, but along a new axis.
    static ndarray stack(ndarray[] arrays, int axis) {
        if (arrays.length == 0) throw new InvalidShapeException("need at least one array to stack");
        ndarray[] expanded = new ndarray[arrays.length];
        for (int i = 0; i < arrays.length; i++) {
            if (!Arrays.equals(arrays[i].shape, arrays[0].shape)) {
                throw new InvalidShapeException("all input arrays must have the same shape");
            }
            expanded[i] = expandDims(arrays[i], axis);
        }
        return concatenate(expanded, axis);
    }

    static ndarray expandDims(ndarray a, int axis) {
        axis = Shapes.axis(axis, a.ndim() + 1);
        int[] shape = new int[a.ndim() + 1];
        for (int i = 0; i < shape.length; i++) {
            shape[i] = i == axis ? 1 : a.shape[i < axis ? i : i - 1];
        }
        return a.reshape(shape);
    }

    static ndarray squeeze(ndarray a) {
        return a.reshape(Arrays.stream(a.shape).filter(n -> n != 1).toArray());
    }

    static ndarray squeeze(ndarray a, int axis) {
        axis = Shapes.axis(axis, a.ndim());
        if (a.shape[axis] != 1) {
            throw new InvalidShapeException("cannot squeeze axis " + axis + ", its size is " + a.shape[axis] + " and not 1");
        }
        return a.select(axis, 0);
    }

    static ndarray[] split(ndarray a, int sections, int axis) {
        axis = Shapes.axis(axis, a.ndim());
        if (sections <= 0 || a.shape[axis] % sections != 0) {
            throw new InvalidShapeException("array split does not result in an equal division: size "
                + a.shape[axis] + " into " + sections + " parts");
        }
        int[] cuts = new int[sections - 1];
        for (int i = 0; i < cuts.length; i++) {
            cuts[i] = (i + 1) * (a.shape[axis] / sections);
        }
        return split(a, cuts, axis);
    }

    // split(a, {2, 5}) gives a[:2], a[2:5] and a[5:]. All parts are views.
    static ndarray[] split(ndarray a, int[] cuts, int axis) {
        axis = Shapes.axis(axis, a.ndim());
        int length = a.shape[axis];
        ndarray[] parts = new ndarray[cuts.length + 1];
        for (int i = 0; i < parts.length; i++) {
            int start = i == 0 ? 0 : cut(cuts[i - 1], length);
            int stop = i == cuts.length ? length : cut(cuts[i], length);
            parts[i] = a.range(axis, start, Math.max(0, stop - start), 1);
        }
        return parts;
    }

    private static int cut(int index, int length) {
        return Math.max(0, Math.min(index < 0 ? index + length : index, length));
    }

    //---------------------------Sorting----------------------

    static ndarray sort(ndarray a, int axis) {
        ndarray result = a.copy();
        ndarray x = result.swapaxes(axis, -1);
        int length = Loops.rowLength(x.shape);
        int step = Loops.rowStep(x);
        Loops.forEachRow(x.shape, p -> {
            if (x.dtype().isFloat()) {
                double[] row = new double[length];
                for (int i = 0; i < length; i++) row[i] = x.readDouble(p[0] + i * step);
                Arrays.sort(row); // puts NaN last, like NumPy
                for (int i = 0; i < length; i++) x.writeDouble(p[0] + i * step, row[i]);
            } else {
                long[] row = new long[length];
                for (int i = 0; i < length; i++) row[i] = x.readLong(p[0] + i * step);
                Arrays.sort(row);
                for (int i = 0; i < length; i++) x.writeLong(p[0] + i * step, row[i]);
            }
        }, x);
        return result;
    }

    // The indexes that would sort the array. Equal values keep their order.
    static ndarray argsort(ndarray a, int axis) {
        ndarray x = a.swapaxes(axis, -1);
        ndarray out = new ndarray(DType.int64, x.shape);
        int length = Loops.rowLength(x.shape);
        int step = Loops.rowStep(x);
        Loops.forEachRow(x.shape, p -> {
            int start = p[0];
            Integer[] order = new Integer[length];
            for (int i = 0; i < length; i++) order[i] = i;
            if (x.dtype().isFloat()) {
                // "+ 0.0" turns -0.0 into 0.0, because they count as equal.
                Arrays.sort(order, (i, j) -> Double.compare(
                    x.readDouble(start + i * step) + 0.0, x.readDouble(start + j * step) + 0.0));
            } else {
                Arrays.sort(order, (i, j) -> Long.compare(x.readLong(start + i * step), x.readLong(start + j * step)));
            }
            for (int i = 0; i < length; i++) out.writeLong(p[1] + i, order[i]);
        }, x, out);
        return out.swapaxes(axis, -1).copy();
    }

    // The different values, sorted.
    static ndarray unique(ndarray a) {
        ndarray sorted = sort(a.flatten(), 0);
        if (sorted.size() == 0) return sorted;
        ndarray isNew = new ndarray(DType.bool, sorted.shape);
        boolean floats = sorted.dtype().isFloat();
        for (int i = 0; i < sorted.size(); i++) {
            boolean same = i > 0 && (floats
                ? sorted.readDouble(i) == sorted.readDouble(i - 1)
                    || Double.isNaN(sorted.readDouble(i)) && Double.isNaN(sorted.readDouble(i - 1))
                : sorted.readLong(i) == sorted.readLong(i - 1));
            isNew.writeLong(i, same ? 0 : 1);
        }
        return sorted.get(isNew);
    }
}
