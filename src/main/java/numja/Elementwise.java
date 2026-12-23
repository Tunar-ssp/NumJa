package numja;

import java.util.function.DoubleBinaryOperator;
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
    static ndarray binary(BinaryOp op, ndarray a, double scalar, boolean scalarFirst) {
        DType type = a.dtype().toFloat();
        ndarray b = np.full(new int[0], scalar, type);
        return scalarFirst ? compute(op, b, a, type) : compute(op, a, b, type);
    }

    static ndarray binary(BinaryOp op, ndarray a, long scalar, boolean scalarFirst) {
        DType type = a.dtype() == DType.bool ? DType.int64 : a.dtype();
        if (type == DType.int32 && scalar != (int) scalar) {
            throw new InvalidDTypeException(scalar + " does not fit in int32");
        }
        if (op == BinaryOp.DIVIDE) type = type.toFloat();
        ndarray b = np.full(new int[0], scalar);
        return scalarFirst ? compute(op, b, a, type) : compute(op, a, b, type);
    }

    private static ndarray compute(BinaryOp op, ndarray a, ndarray b, DType type) {
        int[] shape = Shapes.broadcast(a.shape, b.shape);
        if (type.isFloat()) {
            ndarray x = a.cast(type).broadcastTo(shape);
            ndarray y = b.cast(type).broadcastTo(shape);
            ndarray out = new ndarray(type, shape);
            if (type == DType.float64) doubles(op.onDoubles, x, y, out);
            else floats(op.onDoubles, x, y, out);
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

    private static void doubles(DoubleBinaryOperator f, ndarray a, ndarray b, ndarray out) {
        double[] x = (double[]) a.data;
        double[] y = (double[]) b.data;
        double[] z = (double[]) out.data;
        int length = Loops.rowLength(out.shape);
        int stepX = Loops.rowStep(a);
        int stepY = Loops.rowStep(b);
        Loops.forEachRow(out.shape, p -> {
            for (int i = 0; i < length; i++) {
                z[p[2] + i] = f.applyAsDouble(x[p[0] + i * stepX], y[p[1] + i * stepY]);
            }
        }, a, b, out);
    }

    // Calculating in double and rounding once gives the correct float32 result for + - * /
    private static void floats(DoubleBinaryOperator f, ndarray a, ndarray b, ndarray out) {
        float[] x = (float[]) a.data;
        float[] y = (float[]) b.data;
        float[] z = (float[]) out.data;
        int length = Loops.rowLength(out.shape);
        int stepX = Loops.rowStep(a);
        int stepY = Loops.rowStep(b);
        Loops.forEachRow(out.shape, p -> {
            for (int i = 0; i < length; i++) {
                z[p[2] + i] = (float) f.applyAsDouble(x[p[0] + i * stepX], y[p[1] + i * stepY]);
            }
        }, a, b, out);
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
