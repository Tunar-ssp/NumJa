package numja;

import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;
import java.lang.reflect.Array;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import numja.exceptions.*;

public class np {
    public static final DType bool = DType.bool;
    public static final DType int32 = DType.int32;
    public static final DType int64 = DType.int64;
    public static final DType float32 = DType.float32;
    public static final DType float64 = DType.float64;

    public static final RandomGenerator random = new RandomGenerator();
    public static final LinearAlgebra linalg = new LinearAlgebra();

    //------------------Creating arrays---------------------
    // Every method here copies its input. Whole numbers become int64, like in Python.

    public static ndarray array(double... values) {
        return new ndarray(values.clone(), float64, new int[] {values.length});
    }

    public static ndarray array(float... values) {
        return new ndarray(values.clone(), float32, new int[] {values.length});
    }

    public static ndarray array(long... values) {
        return new ndarray(values.clone(), int64, new int[] {values.length});
    }

    public static ndarray array(int... values) {
        return array(Arrays.stream(values).asLongStream().toArray());
    }

    public static ndarray array(boolean... values) {
        return new ndarray(values.clone(), bool, new int[] {values.length});
    }

    // An empty array, float64 like np.array([]).
    public static ndarray array() {
        return zeros(0);
    }

    // Any depth of nested Java arrays: double[][], int[][][] ... A single number gives a 0-dimensional array.
    public static ndarray array(Object nested) {
        if (nested instanceof ndarray) return ((ndarray) nested).copy();

        // Follow the first element of each level to find the shape.
        int[] shape = new int[0];
        Object level = nested;
        Class<?> type = nested.getClass();
        while (type.isArray()) {
            int length = level == null ? 0 : Array.getLength(level);
            shape = Arrays.copyOf(shape, shape.length + 1);
            shape[shape.length - 1] = length;
            level = length == 0 || type.getComponentType().isPrimitive() ? null : Array.get(level, 0);
            type = type.getComponentType();
        }
        ndarray result = new ndarray(dtypeOf(type), shape);
        copyNested(nested, result, 0, 0);
        return result;
    }

    private static DType dtypeOf(Class<?> type) {
        if (type == double.class || type == Double.class) return float64;
        if (type == float.class || type == Float.class) return float32;
        if (type == int.class || type == Integer.class || type == long.class || type == Long.class) return int64;
        if (type == boolean.class || type == Boolean.class) return bool;
        throw new InvalidDTypeException("array(): cannot make an array from " + type.getSimpleName());
    }

    private static void copyNested(Object source, ndarray target, int axis, int position) {
        if (axis == target.ndim()) {
            if (source instanceof Boolean) target.writeLong(position, (Boolean) source ? 1 : 0);
            else if (target.dtype().isFloat()) target.writeDouble(position, ((Number) source).doubleValue());
            else target.writeLong(position, ((Number) source).longValue());
            return;
        }
        int length = Array.getLength(source);
        if (length != target.shape[axis]) {
            throw new InvalidShapeException("array(): all rows must have the same length, but found "
                + target.shape[axis] + " and " + length);
        }
        for (int i = 0; i < length; i++) {
            copyNested(Array.get(source, i), target, axis + 1, position + i * target.strides[axis]);
        }
    }

    public static ndarray zeros(int... shape) {
        return new ndarray(float64, shape);
    }

    public static ndarray zeros(int[] shape, DType dtype) {
        return new ndarray(dtype, shape);
    }

    public static ndarray ones(int... shape) {
        return full(shape, 1.0);
    }

    public static ndarray ones(int[] shape, DType dtype) {
        return full(shape, 1.0, dtype);
    }

    public static ndarray full(int[] shape, double value) {
        return full(shape, value, float64);
    }

    public static ndarray full(int[] shape, long value) {
        ndarray result = new ndarray(int64, shape);
        Arrays.fill((long[]) result.data, value);
        return result;
    }

    public static ndarray full(int[] shape, double value, DType dtype) {
        ndarray result = new ndarray(dtype, shape);
        for (int i = 0; i < result.size(); i++) {
            result.writeDouble(i, value);
        }
        return result;
    }

    public static ndarray eye(int n) {
        ndarray result = zeros(n, n);
        for (int i = 0; i < n; i++) {
            result.set(i, i, 1.0);
        }
        return result;
    }

    public static ndarray arange(double start, double end, double step) {
        if (step == 0) throw new IllegalArgumentException("arange(): step cannot be 0");
        int length = (int) Math.max(0, Math.ceil((end - start) / step));
        double[] values = new double[length];
        for (int i = 0; i < length; i++) {
            values[i] = start + i * step;
        }
        return new ndarray(values, float64, new int[] {length});
    }

    public static ndarray arange(double end) {
        return arange(0, end, 1);
    }

    // Whole numbers give an int64 array.
    public static ndarray arange(long start, long end, long step) {
        return arange((double) start, (double) end, (double) step).astype(int64);
    }

    public static ndarray arange(long end) {
        return arange(0L, end, 1L);
    }

    public static ndarray linspace(double start, double end, int num) {
        double[] values = new double[num];
        for (int i = 0; i < num; i++) {
            values[i] = num == 1 ? start : start + i * ((end - start) / (num - 1));
        }
        if (num > 1) values[num - 1] = end; // no rounding error at the end
        return new ndarray(values, float64, new int[] {num});
    }

    //------------------Views---------------------

    public static ndarray transpose(ndarray a) { return a.transpose(); }
    public static ndarray reshape(ndarray a, int... shape) { return a.reshape(shape); }
    public static ndarray broadcastTo(ndarray a, int... shape) { return a.broadcastTo(shape); }
    public static ndarray squeeze(ndarray a) { return Joining.squeeze(a); }
    public static ndarray squeeze(ndarray a, int axis) { return Joining.squeeze(a, axis); }
    public static ndarray expandDims(ndarray a, int axis) { return Joining.expandDims(a, axis); }

    // Equal parts. They are views, so changing a part changes the original.
    public static ndarray[] split(ndarray a, int sections) { return Joining.split(a, sections, 0); }
    public static ndarray[] split(ndarray a, int sections, int axis) { return Joining.split(a, sections, axis); }
    // Parts that are cut at the given indexes.
    public static ndarray[] split(ndarray a, int[] indexes, int axis) { return Joining.split(a, indexes, axis); }

    //------------------Joining and sorting---------------------

    public static ndarray concatenate(ndarray... arrays) { return Joining.concatenate(arrays, 0); }
    public static ndarray concatenate(ndarray[] arrays, int axis) { return Joining.concatenate(arrays, axis); }
    public static ndarray stack(ndarray... arrays) { return Joining.stack(arrays, 0); }
    public static ndarray stack(ndarray[] arrays, int axis) { return Joining.stack(arrays, axis); }

    public static ndarray sort(ndarray a) { return Joining.sort(a, -1); }
    public static ndarray sort(ndarray a, int axis) { return Joining.sort(a, axis); }
    public static ndarray argsort(ndarray a) { return Joining.argsort(a, -1); }
    public static ndarray argsort(ndarray a, int axis) { return Joining.argsort(a, axis); }
    public static ndarray unique(ndarray a) { return Joining.unique(a); }

    //------------------Conditions---------------------

    // x where the condition is true, y everywhere else. All three broadcast.
    public static ndarray where(ndarray condition, ndarray x, ndarray y) { return Masks.where(condition, x, y); }
    public static ndarray where(ndarray condition, ndarray x, double y) { return where(condition, x, Elementwise.scalarFor(x, y)); }
    public static ndarray where(ndarray condition, ndarray x, long y) { return where(condition, x, Elementwise.scalarFor(x, y)); }
    public static ndarray where(ndarray condition, double x, ndarray y) { return where(condition, Elementwise.scalarFor(y, x), y); }
    public static ndarray where(ndarray condition, long x, ndarray y) { return where(condition, Elementwise.scalarFor(y, x), y); }
    public static ndarray where(ndarray condition, double x, double y) { return where(condition, full(new int[0], x), full(new int[0], y)); }
    public static ndarray where(ndarray condition, long x, long y) { return where(condition, full(new int[0], x), full(new int[0], y)); }

    public static ndarray logicalAnd(ndarray a, ndarray b) { return a.astype(bool).multiply(b.astype(bool)); }
    public static ndarray logicalOr(ndarray a, ndarray b) { return a.astype(bool).add(b.astype(bool)); }
    public static ndarray logicalNot(ndarray a) { return a.eq(0); }
    public static ndarray isnan(ndarray a) { return a.ne(a); } // NaN is the only value that is not equal to itself

    public static boolean arrayEqual(ndarray a, ndarray b) {
        return Arrays.equals(a.shape, b.shape) && a.eq(b).all().itemLong() == 1;
    }

    // True if all values are almost equal, with NumPy's standard tolerances.
    public static boolean allclose(ndarray a, ndarray b) {
        ndarray close = abs(a.subtract(b)).le(abs(b).multiply(1e-5).add(1e-8));
        return logicalOr(close, a.eq(b)).all().itemLong() == 1; // a.eq(b) is for infinity
    }

    //------------------Two arrays, with broadcasting---------------------

    public static ndarray add(ndarray a, ndarray b) { return Elementwise.binary(BinaryOp.ADD, a, b); }
    public static ndarray add(ndarray a, double b) { return add(a, Elementwise.scalarFor(a, b)); }
    public static ndarray add(ndarray a, long b) { return add(a, Elementwise.scalarFor(a, b)); }
    public static ndarray add(double a, ndarray b) { return add(Elementwise.scalarFor(b, a), b); }
    public static ndarray add(long a, ndarray b) { return add(Elementwise.scalarFor(b, a), b); }

    public static ndarray subtract(ndarray a, ndarray b) { return Elementwise.binary(BinaryOp.SUBTRACT, a, b); }
    public static ndarray subtract(ndarray a, double b) { return subtract(a, Elementwise.scalarFor(a, b)); }
    public static ndarray subtract(ndarray a, long b) { return subtract(a, Elementwise.scalarFor(a, b)); }
    public static ndarray subtract(double a, ndarray b) { return subtract(Elementwise.scalarFor(b, a), b); }
    public static ndarray subtract(long a, ndarray b) { return subtract(Elementwise.scalarFor(b, a), b); }

    public static ndarray multiply(ndarray a, ndarray b) { return Elementwise.binary(BinaryOp.MULTIPLY, a, b); }
    public static ndarray multiply(ndarray a, double b) { return multiply(a, Elementwise.scalarFor(a, b)); }
    public static ndarray multiply(ndarray a, long b) { return multiply(a, Elementwise.scalarFor(a, b)); }
    public static ndarray multiply(double a, ndarray b) { return multiply(Elementwise.scalarFor(b, a), b); }
    public static ndarray multiply(long a, ndarray b) { return multiply(Elementwise.scalarFor(b, a), b); }

    public static ndarray divide(ndarray a, ndarray b) { return Elementwise.binary(BinaryOp.DIVIDE, a, b); }
    public static ndarray divide(ndarray a, double b) { return divide(a, Elementwise.scalarFor(a, b)); }
    public static ndarray divide(ndarray a, long b) { return divide(a, Elementwise.scalarFor(a, b)); }
    public static ndarray divide(double a, ndarray b) { return divide(Elementwise.scalarFor(b, a), b); }
    public static ndarray divide(long a, ndarray b) { return divide(Elementwise.scalarFor(b, a), b); }

    public static ndarray power(ndarray a, ndarray b) { return Elementwise.binary(BinaryOp.POWER, a, b); }
    public static ndarray power(ndarray a, double b) { return power(a, Elementwise.scalarFor(a, b)); }
    public static ndarray power(ndarray a, long b) { return power(a, Elementwise.scalarFor(a, b)); }

    public static ndarray maximum(ndarray a, ndarray b) { return Elementwise.binary(BinaryOp.MAXIMUM, a, b); }
    public static ndarray maximum(ndarray a, double b) { return maximum(a, Elementwise.scalarFor(a, b)); }
    public static ndarray maximum(ndarray a, long b) { return maximum(a, Elementwise.scalarFor(a, b)); }
    public static ndarray maximum(double a, ndarray b) { return maximum(b, a); }
    public static ndarray maximum(long a, ndarray b) { return maximum(b, a); }

    public static ndarray minimum(ndarray a, ndarray b) { return Elementwise.binary(BinaryOp.MINIMUM, a, b); }
    public static ndarray minimum(ndarray a, double b) { return minimum(a, Elementwise.scalarFor(a, b)); }
    public static ndarray minimum(ndarray a, long b) { return minimum(a, Elementwise.scalarFor(a, b)); }

    //------------------One array---------------------

    public static ndarray exp(ndarray a) { return Elementwise.unary(a, Math::exp); }
    public static ndarray log(ndarray a) { return Elementwise.unary(a, Math::log); }
    public static ndarray sqrt(ndarray a) { return Elementwise.unary(a, Math::sqrt); }
    public static ndarray sin(ndarray a) { return Elementwise.unary(a, Math::sin); }
    public static ndarray cos(ndarray a) { return Elementwise.unary(a, Math::cos); }
    public static ndarray tanh(ndarray a) { return Elementwise.unary(a, Math::tanh); }
    public static ndarray abs(ndarray a) { return Elementwise.unary(a, Math::abs, Math::abs); }
    public static ndarray clip(ndarray a, double min, double max) { return minimum(maximum(a, min), max); }
    public static ndarray clip(ndarray a, long min, long max) { return minimum(maximum(a, min), max); }
    public static ndarray negative(ndarray a) { return Elementwise.unary(a, x -> -x, x -> -x); }

    // Softmax along the last axis, so every row of a batch becomes its own set of probabilities.
    public static ndarray softmax(ndarray a) {
        return softmax(a, -1);
    }

    // The values along the axis sum to 1.
    public static ndarray softmax(ndarray a, int axis) {
        // Put the axis last, so that every row can be calculated on its own.
        ndarray x = a.astype(a.dtype().toFloat()).swapaxes(axis, -1);
        int length = Loops.rowLength(x.shape);
        int step = Loops.rowStep(x);
        Loops.forEachRow(x.shape, p -> {
            // exp(1000) is infinity. Subtracting the max makes the largest exponent 0,
            // and does not change the answer because the factor exp(-max) cancels out.
            double max = Double.NEGATIVE_INFINITY;
            for (int i = 0; i < length; i++) {
                max = Math.max(max, x.readDouble(p[0] + i * step));
            }
            double[] exps = new double[length];
            double sum = 0;
            for (int i = 0; i < length; i++) {
                exps[i] = Math.exp(x.readDouble(p[0] + i * step) - max);
                sum += exps[i];
            }
            for (int i = 0; i < length; i++) {
                x.writeDouble(p[0] + i * step, exps[i] / sum);
            }
        }, x);
        return x.swapaxes(axis, -1);
    }

    //------------------Results along an axis---------------------
    // Without an axis the whole array is used, and the result has 0 dimensions (see item()).
    // keepdims leaves the used axis in the shape with size 1, so the result still broadcasts.

    public static ndarray sum(ndarray a) { return Reductions.reduceAll(a, Reductions.sumType(a), Reductions::sum); }
    public static ndarray sum(ndarray a, int axis) { return sum(a, axis, false); }
    public static ndarray sum(ndarray a, int axis, boolean keepdims) {
        return Reductions.reduce(a, axis, keepdims, Reductions.sumType(a), Reductions::sum);
    }

    public static ndarray mean(ndarray a) { return Reductions.reduceAll(a, a.dtype().toFloat(), Reductions::mean); }
    public static ndarray mean(ndarray a, int axis) { return mean(a, axis, false); }
    public static ndarray mean(ndarray a, int axis, boolean keepdims) {
        return Reductions.reduce(a, axis, keepdims, a.dtype().toFloat(), Reductions::mean);
    }

    public static ndarray max(ndarray a) { return Reductions.reduceAll(a, a.dtype(), Reductions::max); }
    public static ndarray max(ndarray a, int axis) { return max(a, axis, false); }
    public static ndarray max(ndarray a, int axis, boolean keepdims) {
        return Reductions.reduce(a, axis, keepdims, a.dtype(), Reductions::max);
    }

    public static ndarray min(ndarray a) { return Reductions.reduceAll(a, a.dtype(), Reductions::min); }
    public static ndarray min(ndarray a, int axis) { return min(a, axis, false); }
    public static ndarray min(ndarray a, int axis, boolean keepdims) {
        return Reductions.reduce(a, axis, keepdims, a.dtype(), Reductions::min);
    }

    public static ndarray argmax(ndarray a) { return Reductions.reduceAll(a, int64, Reductions::argmax); }
    public static ndarray argmax(ndarray a, int axis) { return argmax(a, axis, false); }
    public static ndarray argmax(ndarray a, int axis, boolean keepdims) {
        return Reductions.reduce(a, axis, keepdims, int64, Reductions::argmax);
    }

    public static ndarray argmin(ndarray a) { return Reductions.reduceAll(a, int64, Reductions::argmin); }
    public static ndarray argmin(ndarray a, int axis) { return argmin(a, axis, false); }
    public static ndarray argmin(ndarray a, int axis, boolean keepdims) {
        return Reductions.reduce(a, axis, keepdims, int64, Reductions::argmin);
    }

    public static ndarray any(ndarray a) { return Reductions.reduceAll(a, bool, Reductions::any); }
    public static ndarray any(ndarray a, int axis) { return any(a, axis, false); }
    public static ndarray any(ndarray a, int axis, boolean keepdims) {
        return Reductions.reduce(a, axis, keepdims, bool, Reductions::any);
    }

    public static ndarray all(ndarray a) { return Reductions.reduceAll(a, bool, Reductions::all); }
    public static ndarray all(ndarray a, int axis) { return all(a, axis, false); }
    public static ndarray all(ndarray a, int axis, boolean keepdims) {
        return Reductions.reduce(a, axis, keepdims, bool, Reductions::all);
    }

    public static ndarray var(ndarray a) { return var(a.reshape(a.size()), 0, false, 0); }
    public static ndarray var(ndarray a, int axis) { return var(a, axis, false, 0); }
    public static ndarray var(ndarray a, int axis, boolean keepdims) { return var(a, axis, keepdims, 0); }
    public static ndarray var(ndarray a, int axis, boolean keepdims, int ddof) {
        return Reductions.reduce(a, axis, keepdims, a.dtype().toFloat(), (x, start, step, length, out, position) ->
            out.writeDouble(position, Reductions.variance(x, start, step, length, ddof)));
    }

    public static ndarray std(ndarray a) { return sqrt(var(a)); }
    public static ndarray std(ndarray a, int axis) { return sqrt(var(a, axis)); }
    public static ndarray std(ndarray a, int axis, boolean keepdims) { return sqrt(var(a, axis, keepdims)); }
    public static ndarray std(ndarray a, int axis, boolean keepdims, int ddof) { return sqrt(var(a, axis, keepdims, ddof)); }

    //------------------Matrix Multiplication---------------------

    public static ndarray matmul(ndarray a, ndarray b) {
        return Matmul.matmul(a, b);
    }

    public static ndarray dot(ndarray a, ndarray b) {
        if (a.ndim() == 0 || b.ndim() == 0) return multiply(a, b);
        if (b.ndim() > 2) {
            // NumPy's dot and matmul are only different from here on, and NumPy itself recommends matmul.
            throw new DimensionMismatchException("dot(): the second array can have at most 2 dimensions, use matmul");
        }
        return matmul(a, b);
    }

    //-------------Saving and Loading------------
    // .npy files, the same format that NumPy uses. Like NumPy, save adds ".npy" to the name if it is missing.
    public static void save(String filename, ndarray a) throws IOException {
        NpyFile.save(Path.of(filename.endsWith(".npy") ? filename : filename + ".npy"), a);
    }

    public static ndarray load(String filename) throws IOException {
        return NpyFile.load(Path.of(filename));
    }

    public static ndarray loadCSV(String path, boolean hasHeader) throws IOException {
        List<double[]> rows = new ArrayList<>();
        try (BufferedReader br = new BufferedReader(new FileReader(path))) {
            if (hasHeader) br.readLine();
            String line;
            while ((line = br.readLine()) != null) {
                rows.add(Arrays.stream(line.split(",")).mapToDouble(Double::parseDouble).toArray());
            }
        }
        return array(rows.toArray(new double[0][]));
    }
}
