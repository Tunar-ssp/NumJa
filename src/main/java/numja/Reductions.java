package numja;

import numja.exceptions.InvalidShapeException;

// Operations that turn a whole axis into one value: sum, mean, max ...
final class Reductions {
    private Reductions() {}

    // Reads "length" values of x (at start, start + step, ...) and writes one value to out.
    interface RowReducer {
        void run(ndarray x, int start, int step, int length, ndarray out, int position);
    }

    // The whole array: look at it as one long axis. The result has 0 dimensions.
    static ndarray reduceAll(ndarray a, DType type, RowReducer reducer) {
        return reduce(a.reshape(a.size()), 0, false, type, reducer);
    }

    static ndarray reduce(ndarray a, int axis, boolean keepdims, DType type, RowReducer reducer) {
        axis = Shapes.axis(axis, a.ndim());
        int length = a.shape[axis];

        // Shrink the axis to size 1. Then both arrays have matching axes and can be walked together.
        ndarray starts = a.range(axis, 0, Math.min(length, 1), 1);
        int[] shape = a.shape();
        shape[axis] = 1;
        ndarray out = new ndarray(type, shape);
        if (length == 0) {
            // Nothing to read, but for example a sum still gives 0.
            for (int i = 0; i < out.size(); i++) reducer.run(a, 0, 0, 0, out, i);
        } else {
            int step = a.strides[axis];
            int rowLength = Loops.rowLength(shape);
            int rowStep = Loops.rowStep(starts);
            int outStep = Loops.rowStep(out);
            Loops.forEachRow(shape, p -> {
                for (int i = 0; i < rowLength; i++) {
                    reducer.run(a, p[0] + i * rowStep, step, length, out, p[1] + i * outStep);
                }
            }, starts, out);
        }
        return keepdims ? out : out.select(axis, 0);
    }

    //---------------------------The reducers----------------------

    static DType sumType(ndarray a) {
        return a.dtype().isFloat() ? a.dtype() : DType.int64;
    }

    static void sum(ndarray x, int start, int step, int length, ndarray out, int position) {
        if (x.dtype().isFloat()) {
            out.writeDouble(position, sumOf(x, start, step, length));
        } else {
            long total = 0;
            for (int i = 0; i < length; i++) total += x.readLong(start + i * step);
            out.writeLong(position, total);
        }
    }

    static void mean(ndarray x, int start, int step, int length, ndarray out, int position) {
        out.writeDouble(position, sumOf(x, start, step, length) / length);
    }

    // The average squared distance to the mean. ddof=1 divides by n-1 instead of n.
    static double variance(ndarray x, int start, int step, int length, int ddof) {
        double mean = sumOf(x, start, step, length) / length;
        double total = 0;
        for (int i = 0; i < length; i++) {
            double distance = x.readDouble(start + i * step) - mean;
            total += distance * distance;
        }
        return total / Math.max(0, length - ddof);
    }

    // Four running totals at once: the CPU can do these additions side by side,
    // while a single total would have to wait for every addition to finish.
    private static double sumOf(ndarray x, int start, int step, int length) {
        double total0 = 0;
        double total1 = 0;
        double total2 = 0;
        double total3 = 0;
        int i = 0;
        for (; i + 4 <= length; i += 4) {
            int position = start + i * step;
            total0 += x.readDouble(position);
            total1 += x.readDouble(position + step);
            total2 += x.readDouble(position + 2 * step);
            total3 += x.readDouble(position + 3 * step);
        }
        for (; i < length; i++) total0 += x.readDouble(start + i * step);
        return (total0 + total1) + (total2 + total3);
    }

    static void max(ndarray x, int start, int step, int length, ndarray out, int position) {
        copyBest(x, start, step, best(x, start, step, length, true, "maximum"), out, position);
    }

    static void min(ndarray x, int start, int step, int length, ndarray out, int position) {
        copyBest(x, start, step, best(x, start, step, length, false, "minimum"), out, position);
    }

    static void argmax(ndarray x, int start, int step, int length, ndarray out, int position) {
        out.writeLong(position, best(x, start, step, length, true, "argmax"));
    }

    static void argmin(ndarray x, int start, int step, int length, ndarray out, int position) {
        out.writeLong(position, best(x, start, step, length, false, "argmin"));
    }

    private static void copyBest(ndarray x, int start, int step, int best, ndarray out, int position) {
        if (x.dtype().isFloat()) out.writeDouble(position, x.readDouble(start + best * step));
        else out.writeLong(position, x.readLong(start + best * step));
    }

    // Where the largest (or smallest) value is. The first one wins, and NaN beats everything.
    private static int best(ndarray x, int start, int step, int length, boolean largest, String name) {
        if (length == 0) {
            throw new InvalidShapeException("zero-size array to reduction operation " + name + " which has no identity");
        }
        int best = 0;
        if (x.dtype().isFloat()) {
            double bestValue = x.readDouble(start);
            for (int i = 1; i < length && !Double.isNaN(bestValue); i++) {
                double value = x.readDouble(start + i * step);
                if ((largest ? value > bestValue : value < bestValue) || Double.isNaN(value)) {
                    best = i;
                    bestValue = value;
                }
            }
        } else {
            long bestValue = x.readLong(start);
            for (int i = 1; i < length; i++) {
                long value = x.readLong(start + i * step);
                if (largest ? value > bestValue : value < bestValue) {
                    best = i;
                    bestValue = value;
                }
            }
        }
        return best;
    }

    static void any(ndarray x, int start, int step, int length, ndarray out, int position) {
        boolean found = false;
        for (int i = 0; i < length && !found; i++) found = x.readDouble(start + i * step) != 0;
        out.writeLong(position, found ? 1 : 0);
    }

    static void all(ndarray x, int start, int step, int length, ndarray out, int position) {
        boolean all = true;
        for (int i = 0; i < length && all; i++) all = x.readDouble(start + i * step) != 0;
        out.writeLong(position, all ? 1 : 0);
    }
}
