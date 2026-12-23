package numja;

import java.io.*;
import java.lang.reflect.Array;
import java.util.Arrays;
import java.util.Random;
import java.util.function.DoubleUnaryOperator;
import numja.exceptions.*;

public class np {
    public static final DType bool = DType.bool;
    public static final DType int32 = DType.int32;
    public static final DType int64 = DType.int64;
    public static final DType float32 = DType.float32;
    public static final DType float64 = DType.float64;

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

    // Uniform random numbers from 0 to 1.
    public static ndarray random(int... shape) {
        Random rand = new Random();
        double[] values = new double[Shapes.size(shape)];
        for (int i = 0; i < values.length; i++) {
            values[i] = rand.nextDouble();
        }
        return new ndarray(values, float64, shape);
    }

    // Random numbers from the normal distribution (mean 0, standard deviation 1).
    // Pass new Random(seed) to get the same numbers every run.
    public static ndarray randn(Random rand, int... shape) {
        double[] values = new double[Shapes.size(shape)];
        for (int i = 0; i < values.length; i++) {
            values[i] = rand.nextGaussian();
        }
        return new ndarray(values, float64, shape);
    }

    //------------------Views---------------------

    public static ndarray transpose(ndarray a) { return a.transpose(); }
    public static ndarray reshape(ndarray a, int... shape) { return a.reshape(shape); }
    public static ndarray broadcastTo(ndarray a, int... shape) { return a.broadcastTo(shape); }

    //------------------Two arrays, with broadcasting---------------------

    public static ndarray add(ndarray a, ndarray b) { return Elementwise.binary(BinaryOp.ADD, a, b); }
    public static ndarray add(ndarray a, double b) { return Elementwise.binary(BinaryOp.ADD, a, b, false); }
    public static ndarray add(ndarray a, long b) { return Elementwise.binary(BinaryOp.ADD, a, b, false); }
    public static ndarray add(double a, ndarray b) { return Elementwise.binary(BinaryOp.ADD, b, a, true); }
    public static ndarray add(long a, ndarray b) { return Elementwise.binary(BinaryOp.ADD, b, a, true); }

    public static ndarray subtract(ndarray a, ndarray b) { return Elementwise.binary(BinaryOp.SUBTRACT, a, b); }
    public static ndarray subtract(ndarray a, double b) { return Elementwise.binary(BinaryOp.SUBTRACT, a, b, false); }
    public static ndarray subtract(ndarray a, long b) { return Elementwise.binary(BinaryOp.SUBTRACT, a, b, false); }
    public static ndarray subtract(double a, ndarray b) { return Elementwise.binary(BinaryOp.SUBTRACT, b, a, true); }
    public static ndarray subtract(long a, ndarray b) { return Elementwise.binary(BinaryOp.SUBTRACT, b, a, true); }

    public static ndarray multiply(ndarray a, ndarray b) { return Elementwise.binary(BinaryOp.MULTIPLY, a, b); }
    public static ndarray multiply(ndarray a, double b) { return Elementwise.binary(BinaryOp.MULTIPLY, a, b, false); }
    public static ndarray multiply(ndarray a, long b) { return Elementwise.binary(BinaryOp.MULTIPLY, a, b, false); }
    public static ndarray multiply(double a, ndarray b) { return Elementwise.binary(BinaryOp.MULTIPLY, b, a, true); }
    public static ndarray multiply(long a, ndarray b) { return Elementwise.binary(BinaryOp.MULTIPLY, b, a, true); }

    public static ndarray divide(ndarray a, ndarray b) { return Elementwise.binary(BinaryOp.DIVIDE, a, b); }
    public static ndarray divide(ndarray a, double b) { return Elementwise.binary(BinaryOp.DIVIDE, a, b, false); }
    public static ndarray divide(ndarray a, long b) { return Elementwise.binary(BinaryOp.DIVIDE, a, b, false); }
    public static ndarray divide(double a, ndarray b) { return Elementwise.binary(BinaryOp.DIVIDE, b, a, true); }
    public static ndarray divide(long a, ndarray b) { return Elementwise.binary(BinaryOp.DIVIDE, b, a, true); }

    public static ndarray power(ndarray a, ndarray b) { return Elementwise.binary(BinaryOp.POWER, a, b); }
    public static ndarray power(ndarray a, double b) { return Elementwise.binary(BinaryOp.POWER, a, b, false); }
    public static ndarray power(ndarray a, long b) { return Elementwise.binary(BinaryOp.POWER, a, b, false); }

    public static ndarray maximum(ndarray a, ndarray b) { return Elementwise.binary(BinaryOp.MAXIMUM, a, b); }
    public static ndarray maximum(ndarray a, double b) { return Elementwise.binary(BinaryOp.MAXIMUM, a, b, false); }
    public static ndarray maximum(ndarray a, long b) { return Elementwise.binary(BinaryOp.MAXIMUM, a, b, false); }
    public static ndarray maximum(double a, ndarray b) { return maximum(b, a); }
    public static ndarray maximum(long a, ndarray b) { return maximum(b, a); }

    public static ndarray minimum(ndarray a, ndarray b) { return Elementwise.binary(BinaryOp.MINIMUM, a, b); }
    public static ndarray minimum(ndarray a, double b) { return Elementwise.binary(BinaryOp.MINIMUM, a, b, false); }
    public static ndarray minimum(ndarray a, long b) { return Elementwise.binary(BinaryOp.MINIMUM, a, b, false); }

    //------------------One array---------------------

    public static ndarray exp(ndarray a) { return Elementwise.unary(a, Math::exp); }
    public static ndarray log(ndarray a) { return Elementwise.unary(a, Math::log); }
    public static ndarray sqrt(ndarray a) { return Elementwise.unary(a, Math::sqrt); }
    public static ndarray sin(ndarray a) { return Elementwise.unary(a, Math::sin); }
    public static ndarray cos(ndarray a) { return Elementwise.unary(a, Math::cos); }
    public static ndarray tanh(ndarray a) { return Elementwise.unary(a, Math::tanh); }
    public static ndarray abs(ndarray a) { return Elementwise.unary(a, Math::abs, Math::abs); }
    public static ndarray negative(ndarray a) { return Elementwise.unary(a, x -> -x, x -> -x); }

    // 1 where the value is above the threshold, 0 everywhere else.
    public static ndarray mask(ndarray a, double threshold) {
        DoubleUnaryOperator above = x -> x > threshold ? 1.0 : 0.0;
        return Elementwise.unary(a, above);
    }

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

    //------------------Whole-array results---------------------

    public static ndarray sum(ndarray a) {
        if (a.dtype().isFloat()) {
            double total = 0;
            for (double value : a.toDoubleArray()) total += value;
            return full(new int[0], total, a.dtype());
        }
        long total = 0;
        for (long value : (long[]) a.astype(int64).data) total += value;
        return full(new int[0], total);
    }

    public static ndarray mean(ndarray a) {
        return sum(a).divide(a.size());
    }

    public static ndarray max(ndarray a) {
        return a.flatten().get("" + argmax(a).itemLong()).copy();
    }

    public static ndarray min(ndarray a) {
        return negative(max(negative(a)));
    }

    // The position of the largest value, counted as if the array was flat.
    public static ndarray argmax(ndarray a) {
        if (a.size() == 0) {
            throw new InvalidShapeException("attempt to get argmax of an empty sequence");
        }
        ndarray flat = a.flatten();
        int best = 0;
        for (int i = 1; i < flat.size(); i++) {
            if (flat.readDouble(i) > flat.readDouble(best)) best = i;
        }
        return full(new int[0], (long) best);
    }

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
    public static void save(ndarray arr, String filename) throws IOException {
        if (!filename.endsWith(".njz")) filename += ".njz";
        if (arr.ndim() != 2) throw new InvalidShapeException("save(): only 2-dimensional arrays can be saved for now");

        try (DataOutputStream dos = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(filename)))) {
            dos.writeInt(arr.shape[0]);
            dos.writeInt(arr.shape[1]);
            for (double value : arr.toDoubleArray()) {
                dos.writeDouble(value);
            }
        }
    }

    public static ndarray load(String filename) throws IOException {
        try (DataInputStream dis = new DataInputStream(new BufferedInputStream(new FileInputStream(filename)))) {
            ndarray result = zeros(dis.readInt(), dis.readInt());
            double[] values = (double[]) result.data;
            for (int i = 0; i < values.length; i++) {
                values[i] = dis.readDouble();
            }
            return result;
        }
    }

    public static ndarray loadCSV(String path, boolean hasHeader) throws IOException {
        java.util.List<double[]> rows = new java.util.ArrayList<>();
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
