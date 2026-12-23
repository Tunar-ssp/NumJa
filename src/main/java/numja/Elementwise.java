package numja;

import java.util.Arrays;
import java.util.function.DoubleUnaryOperator;
import java.util.function.LongBinaryOperator;
import java.util.function.LongUnaryOperator;
import numja.exceptions.InvalidDTypeException;

// Runs an operation on every element, with broadcasting and dtype promotion.
final class Elementwise {
    private Elementwise() {}

    static ndarray binary(BinaryOp op, ndarray a, ndarray b) {
        DType type = DType.promote(a.dtype(), b.dtype());
        if (op == BinaryOp.DIVIDE) type = type.toFloat();
        if (type == DType.bool && op == BinaryOp.SUBTRACT) {
            throw new InvalidDTypeException("subtract is not supported for two bool arrays, use notEqual instead");
        }
        return compute(op, a, b, type);
    }

    // Scalars are "weak" like in NumPy: they follow the array's dtype when they can.
    // float32 array * 2.5 stays float32, but int64 array * 2.5 must become float64.
    static ndarray scalarFor(ndarray a, double scalar) {
        return np.full(new int[0], scalar, a.dtype().toFloat());
    }

    static ndarray scalarFor(ndarray a, long scalar) {
        if (a.dtype() == DType.int32 && scalar != (int) scalar) {
            throw new InvalidDTypeException(scalar + " does not fit in int32");
        }
        ndarray value = np.full(new int[0], scalar);
        return a.dtype() == DType.bool ? value : value.cast(a.dtype());
    }

    static ndarray compare(CompareOp op, ndarray a, ndarray b) {
        DType type = DType.promote(a.dtype(), b.dtype());
        int[] shape = Shapes.broadcast(a.shape, b.shape);
        ndarray x = a.cast(type).broadcastTo(shape);
        ndarray y = b.cast(type).broadcastTo(shape);
        ndarray out = new ndarray(DType.bool, shape);
        boolean[] z = (boolean[]) out.data;
        int length = Loops.rowLength(shape);
        int stepX = Loops.rowStep(x);
        int stepY = Loops.rowStep(y);
        Loops.forEachRow(shape, p -> {
            for (int i = 0; i < length; i++) {
                int placeX = p[0] + i * stepX;
                int placeY = p[1] + i * stepY;
                z[p[2] + i] = type.isFloat()
                    ? op.test(x.readDouble(placeX), y.readDouble(placeY))
                    : op.test(x.readLong(placeX), y.readLong(placeY));
            }
        }, x, y, out);
        return out;
    }

    private static ndarray compute(BinaryOp op, ndarray a, ndarray b, DType type) {
        int[] shape = Shapes.broadcast(a.shape, b.shape);
        if (type.isFloat()) {
            ndarray x = a.cast(type).broadcastTo(shape);
            ndarray y = b.cast(type).broadcastTo(shape);
            ndarray out = new ndarray(type, shape);
            if (type == DType.float64) doubles(op, x, y, out);
            else floats(op, x, y, out);
            return out;
        }
        // int32 and bool are calculated as int64 and then turned back, which also
        // gives int32 its normal wrap-around when a result is too big.
        ndarray x = a.cast(DType.int64).broadcastTo(shape);
        ndarray y = b.cast(DType.int64).broadcastTo(shape);
        ndarray out = new ndarray(DType.int64, shape);
        longs(op.onLongs, x, y, out);
        return out.cast(type);
    }

    // The values are copied to small arrays, calculated there, and copied back. These arrays fit in the
    // CPU cache, and Java turns such simple loops into instructions that handle many numbers at once.
    private static final int PIECE = 1024;

    private static void doubles(BinaryOp op, ndarray a, ndarray b, ndarray out) {
        int length = Loops.rowLength(out.shape);
        int stepX = Loops.rowStep(a);
        int stepY = Loops.rowStep(b);
        int size = Math.min(length, PIECE);
        double[] x = new double[size];
        double[] y = new double[size];
        double[] z = new double[size];
        Loops.forEachRow(out.shape, p -> {
            for (int done = 0; done < length; done += size) {
                int count = Math.min(size, length - done);
                pack((double[]) a.data, p[0] + done * stepX, stepX, x, count);
                pack((double[]) b.data, p[1] + done * stepY, stepY, y, count);
                calculate(op, x, y, z);
                System.arraycopy(z, 0, out.data, p[2] + done, count);
            }
        }, a, b, out);
    }

    private static void pack(double[] from, int start, int step, double[] to, int count) {
        if (step == 1) System.arraycopy(from, start, to, 0, count);
        else if (step == 0) Arrays.fill(to, 0, count, from[start]);
        else for (int i = 0; i < count; i++) to[i] = from[start + i * step];
    }

    private static void calculate(BinaryOp op, double[] x, double[] y, double[] z) {
        switch (op) {
            case ADD:
                for (int i = 0; i < z.length; i++) z[i] = x[i] + y[i];
                break;
            case SUBTRACT:
                for (int i = 0; i < z.length; i++) z[i] = x[i] - y[i];
                break;
            case MULTIPLY:
                for (int i = 0; i < z.length; i++) z[i] = x[i] * y[i];
                break;
            case DIVIDE:
                for (int i = 0; i < z.length; i++) z[i] = x[i] / y[i];
                break;
            default:
                for (int i = 0; i < z.length; i++) z[i] = op.onDoubles.applyAsDouble(x[i], y[i]);
        }
    }

    // The same for float32.
    private static void floats(BinaryOp op, ndarray a, ndarray b, ndarray out) {
        int length = Loops.rowLength(out.shape);
        int stepX = Loops.rowStep(a);
        int stepY = Loops.rowStep(b);
        int size = Math.min(length, PIECE);
        float[] x = new float[size];
        float[] y = new float[size];
        float[] z = new float[size];
        Loops.forEachRow(out.shape, p -> {
            for (int done = 0; done < length; done += size) {
                int count = Math.min(size, length - done);
                pack((float[]) a.data, p[0] + done * stepX, stepX, x, count);
                pack((float[]) b.data, p[1] + done * stepY, stepY, y, count);
                calculate(op, x, y, z);
                System.arraycopy(z, 0, out.data, p[2] + done, count);
            }
        }, a, b, out);
    }

    private static void pack(float[] from, int start, int step, float[] to, int count) {
        if (step == 1) System.arraycopy(from, start, to, 0, count);
        else if (step == 0) Arrays.fill(to, 0, count, from[start]);
        else for (int i = 0; i < count; i++) to[i] = from[start + i * step];
    }

    private static void calculate(BinaryOp op, float[] x, float[] y, float[] z) {
        switch (op) {
            case ADD:
                for (int i = 0; i < z.length; i++) z[i] = x[i] + y[i];
                break;
            case SUBTRACT:
                for (int i = 0; i < z.length; i++) z[i] = x[i] - y[i];
                break;
            case MULTIPLY:
                for (int i = 0; i < z.length; i++) z[i] = x[i] * y[i];
                break;
            case DIVIDE:
                for (int i = 0; i < z.length; i++) z[i] = x[i] / y[i];
                break;
            default:
                for (int i = 0; i < z.length; i++) z[i] = (float) op.onDoubles.applyAsDouble(x[i], y[i]);
        }
    }

    private static void longs(LongBinaryOperator f, ndarray a, ndarray b, ndarray out) {
        long[] x = (long[]) a.data;
        long[] y = (long[]) b.data;
        long[] z = (long[]) out.data;
        int length = Loops.rowLength(out.shape);
        int stepX = Loops.rowStep(a);
        int stepY = Loops.rowStep(b);
        Loops.forEachRow(out.shape, p -> {
            for (int i = 0; i < length; i++) {
                z[p[2] + i] = f.applyAsLong(x[p[0] + i * stepX], y[p[1] + i * stepY]);
            }
        }, a, b, out);
    }

    // exp, log, sqrt ...: the result is always a float.
    static ndarray unary(ndarray a, DoubleUnaryOperator f) {
        ndarray x = a.cast(a.dtype().toFloat());
        ndarray out = new ndarray(x.dtype(), a.shape);
        int length = Loops.rowLength(a.shape);
        int step = Loops.rowStep(x);
        Loops.forEachRow(a.shape, p -> {
            for (int i = 0; i < length; i++) {
                out.writeDouble(p[1] + i, f.applyAsDouble(x.readDouble(p[0] + i * step)));
            }
        }, x, out);
        return out;
    }

    // abs, negative: the result keeps the dtype.
    static ndarray unary(ndarray a, DoubleUnaryOperator onDoubles, LongUnaryOperator onLongs) {
        if (a.dtype().isFloat()) return unary(a, onDoubles);
        ndarray out = new ndarray(a.dtype(), a.shape);
        int length = Loops.rowLength(a.shape);
        int step = Loops.rowStep(a);
        Loops.forEachRow(a.shape, p -> {
            for (int i = 0; i < length; i++) {
                out.writeLong(p[1] + i, onLongs.applyAsLong(a.readLong(p[0] + i * step)));
            }
        }, a, out);
        return out;
    }
}
